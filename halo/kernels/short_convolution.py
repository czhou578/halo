"""Inkling 2's short convolutions as one Triton kernel per direction: the depthwise causal taps (per channel, or per
channel plus per token and head on the full layers' keys and values), the padding mask, the stop at a packed
document's start, the residual and the output scale, in fp32 registers. Each reads its ``[..., channels]`` input in
place at the run dtype, with no transposed or fp32 copy, and the backward recomputes from the same inputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_BLOCK_T = 32
_BLOCK_C = 128
# Row tiles one backward program sums a weight gradient over, which sizes its partial-sum buffer.
_WEIGHT_GRAD_ROW_TILES = 8


def uses_short_convolution_kernel() -> bool:
    """``HALO_SHORT_CONVOLUTION_KERNEL``, read per call so a test or an A/B toggles it without reinstalling."""
    return env_flag("HALO_SHORT_CONVOLUTION_KERNEL", True)


@triton.jit
def _tap_reach(positions_ptr, offsets, valid, seq_len, has_positions):
    """How far back each token's taps read: its offset in the row, cut at its document's start when the row carries
    document positions."""
    position = tl.load(positions_ptr + offsets, mask=valid & (has_positions != 0), other=seq_len)
    return tl.minimum(offsets, position)


@triton.jit
def _masked_source(x_ptr, mask_ptr, rows, cols, n_cols, valid, col_mask, has_mask):
    """``x * mask`` at ``rows`` in fp32, zero where not ``valid``."""
    source = tl.load(
        x_ptr + rows[:, None] * n_cols + cols[None, :], mask=valid[:, None] & col_mask[None, :], other=0.0
    )
    keep = tl.load(mask_ptr + rows, mask=valid & (has_mask != 0), other=1.0)
    return source.to(tl.float32) * keep[:, None]


# The row counts change with every step; specialized, a count of 1 or off a multiple of 16 would compile its own binary.
@triton.jit(do_not_specialize=["n_rows", "seq_len", "has_mask", "has_positions"])
def _short_conv_fwd_kernel(
    x_ptr,
    weight_ptr,
    mask_ptr,
    positions_ptr,
    out_ptr,
    n_rows,
    seq_len,
    n_cols,
    has_mask,
    has_positions,
    divisor,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    reach = _tap_reach(positions_ptr, rows % seq_len, row_mask, seq_len, has_positions)
    tile = rows[:, None] * n_cols + cols[None, :]
    tile_mask = row_mask[:, None] & col_mask[None, :]
    acc = tl.load(x_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32)
    for lag in tl.static_range(KERNEL_SIZE):
        # nn.Conv1d's last tap weights the current token.
        weight = tl.load(weight_ptr + cols * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=col_mask, other=0.0)
        source = _masked_source(
            x_ptr, mask_ptr, rows - lag, cols, n_cols, row_mask & (reach >= lag), col_mask, has_mask
        )
        acc += weight[None, :] * source
    tl.store(out_ptr + tile, acc / divisor, mask=tile_mask)


@triton.jit(do_not_specialize=["n_rows", "seq_len", "has_mask", "has_positions", "row_tiles"])
def _short_conv_bwd_kernel(
    x_ptr,
    weight_ptr,
    mask_ptr,
    positions_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_weight_ptr,
    n_rows,
    seq_len,
    n_cols,
    has_mask,
    has_positions,
    divisor,
    row_tiles,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_POW: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols
    taps = tl.arange(0, KERNEL_POW)
    grad_weight = tl.zeros((BLOCK_C, KERNEL_POW), tl.float32)
    for tile_index in range(row_tiles):
        rows = (tl.program_id(0).to(tl.int64) * row_tiles + tile_index) * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < n_rows
        offsets = rows % seq_len
        tile = rows[:, None] * n_cols + cols[None, :]
        tile_mask = row_mask[:, None] & col_mask[None, :]
        grad = tl.load(grad_out_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32) / divisor
        keep = tl.load(mask_ptr + rows, mask=row_mask & (has_mask != 0), other=1.0)
        reach = _tap_reach(positions_ptr, offsets, row_mask, seq_len, has_positions)
        through_taps = tl.zeros((BLOCK_T, BLOCK_C), tl.float32)
        for lag in tl.static_range(KERNEL_SIZE):
            weight = tl.load(weight_ptr + cols * KERNEL_SIZE + (KERNEL_SIZE - 1 - lag), mask=col_mask, other=0.0)
            # The output ``lag`` tokens on reads this token, if it is in this row and its taps reach back that far.
            reader = rows + lag
            in_row = row_mask & (offsets + lag < seq_len)
            reads = in_row & (_tap_reach(positions_ptr, offsets + lag, in_row, seq_len, has_positions) >= lag)
            reader_grad = tl.load(
                grad_out_ptr + reader[:, None] * n_cols + cols[None, :],
                mask=reads[:, None] & col_mask[None, :],
                other=0.0,
            )
            through_taps += weight[None, :] * (reader_grad.to(tl.float32) / divisor)
            if WEIGHT_GRAD:
                source = _masked_source(
                    x_ptr, mask_ptr, rows - lag, cols, n_cols, row_mask & (reach >= lag), col_mask, has_mask
                )
                per_channel = tl.sum(grad * source, axis=0)
                grad_weight += tl.where(taps[None, :] == KERNEL_SIZE - 1 - lag, per_channel[:, None], 0.0)
        tl.store(grad_x_ptr + tile, grad + keep[:, None] * through_taps, mask=tile_mask)
    if WEIGHT_GRAD:
        partial = grad_weight_ptr + tl.program_id(0).to(tl.int64) * n_cols * KERNEL_SIZE
        tl.store(
            partial + cols[:, None] * KERNEL_SIZE + taps[None, :],
            grad_weight,
            mask=col_mask[:, None] & (taps[None, :] < KERNEL_SIZE),
        )


@triton.jit(do_not_specialize=["n_rows", "seq_len", "has_mask", "has_positions"])
def _dynamic_conv_fwd_kernel(
    x_ptr,
    dynamic_ptr,
    static_ptr,
    mask_ptr,
    positions_ptr,
    out_ptr,
    n_rows,
    seq_len,
    n_heads,
    head_dim,
    has_mask,
    has_positions,
    divisor,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(1)
    n_cols = n_heads * head_dim
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    cols = head * head_dim + dims
    row_mask = rows < n_rows
    col_mask = dims < head_dim
    reach = _tap_reach(positions_ptr, rows % seq_len, row_mask, seq_len, has_positions)
    tile = rows[:, None] * n_cols + cols[None, :]
    tile_mask = row_mask[:, None] & col_mask[None, :]
    acc = tl.load(x_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32)
    for lag in tl.static_range(KERNEL_SIZE):
        reads = row_mask & (reach >= lag)
        static = tl.load(static_ptr + lag * n_cols + cols, mask=col_mask, other=0.0).to(tl.float32)
        dynamic = tl.load(dynamic_ptr + (rows * n_heads + head) * KERNEL_SIZE + lag, mask=row_mask, other=0.0)
        source = _masked_source(x_ptr, mask_ptr, rows - lag, cols, n_cols, reads, col_mask, has_mask)
        acc += (static[None, :] + dynamic.to(tl.float32)[:, None]) * source
    tl.store(out_ptr + tile, acc / divisor, mask=tile_mask)


@triton.jit(do_not_specialize=["n_rows", "seq_len", "has_mask", "has_positions", "row_tiles"])
def _dynamic_conv_bwd_kernel(
    x_ptr,
    dynamic_ptr,
    static_ptr,
    mask_ptr,
    positions_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_dynamic_ptr,
    grad_static_ptr,
    n_rows,
    seq_len,
    n_heads,
    head_dim,
    has_mask,
    has_positions,
    divisor,
    row_tiles,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_POW: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(1)
    n_cols = n_heads * head_dim
    dims = tl.arange(0, BLOCK_D)
    cols = head * head_dim + dims
    col_mask = dims < head_dim
    taps = tl.arange(0, KERNEL_POW)
    grad_static = tl.zeros((KERNEL_POW, BLOCK_D), tl.float32)
    for tile_index in range(row_tiles):
        rows = (tl.program_id(0).to(tl.int64) * row_tiles + tile_index) * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < n_rows
        offsets = rows % seq_len
        tile = rows[:, None] * n_cols + cols[None, :]
        tile_mask = row_mask[:, None] & col_mask[None, :]
        grad = tl.load(grad_out_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32) / divisor
        keep = tl.load(mask_ptr + rows, mask=row_mask & (has_mask != 0), other=1.0)
        reach = _tap_reach(positions_ptr, offsets, row_mask, seq_len, has_positions)
        through_taps = tl.zeros((BLOCK_T, BLOCK_D), tl.float32)
        for lag in tl.static_range(KERNEL_SIZE):
            static = tl.load(static_ptr + lag * n_cols + cols, mask=col_mask, other=0.0).to(tl.float32)
            reader = rows + lag
            in_row = row_mask & (offsets + lag < seq_len)
            reads = in_row & (_tap_reach(positions_ptr, offsets + lag, in_row, seq_len, has_positions) >= lag)
            reader_grad = tl.load(
                grad_out_ptr + reader[:, None] * n_cols + cols[None, :],
                mask=reads[:, None] & col_mask[None, :],
                other=0.0,
            )
            reader_dynamic = tl.load(
                dynamic_ptr + (reader * n_heads + head) * KERNEL_SIZE + lag, mask=reads, other=0.0
            )
            reader_weight = static[None, :] + reader_dynamic.to(tl.float32)[:, None]
            through_taps += reader_weight * (reader_grad.to(tl.float32) / divisor)
            source = _masked_source(
                x_ptr, mask_ptr, rows - lag, cols, n_cols, row_mask & (reach >= lag), col_mask, has_mask
            )
            products = grad * source
            tl.store(
                grad_dynamic_ptr + (rows * n_heads + head) * KERNEL_SIZE + lag, tl.sum(products, axis=1), mask=row_mask
            )
            if WEIGHT_GRAD:
                grad_static += tl.where(taps[:, None] == lag, tl.sum(products, axis=0)[None, :], 0.0)
        tl.store(grad_x_ptr + tile, grad + keep[:, None] * through_taps, mask=tile_mask)
    if WEIGHT_GRAD:
        partial = grad_static_ptr + tl.program_id(0).to(tl.int64) * KERNEL_SIZE * n_cols
        tl.store(
            partial + taps[:, None] * n_cols + cols[None, :],
            grad_static,
            mask=(taps[:, None] < KERNEL_SIZE) & col_mask[None, :],
        )


def _flag_and_pointer(t: torch.Tensor | None, dtype: torch.dtype, device: torch.device) -> tuple[int, torch.Tensor]:
    """``(1, t)``, or ``(0, one element of dtype)`` for an absent input: the kernel reads it only behind the flag, and
    a dtype fixed per argument keeps one binary."""
    if t is None:
        return 0, torch.empty(1, dtype=dtype, device=device)
    return 1, t


def _row_grid(n_rows: int, weight_grad: bool) -> tuple[int, int]:
    """``(programs along the rows, row tiles each)``."""
    row_tiles = _WEIGHT_GRAD_ROW_TILES if weight_grad else 1
    return triton.cdiv(triton.cdiv(n_rows, _BLOCK_T), row_tiles), row_tiles


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, mask, positions, divisor):
        seq_len, n_cols = hidden_states.shape[-2:]
        x = hidden_states.contiguous()
        n_rows = x.numel() // n_cols
        out = torch.empty_like(x)
        has_mask, mask_arg = _flag_and_pointer(mask, torch.float32, x.device)
        has_positions, positions_arg = _flag_and_pointer(positions, torch.int64, x.device)
        grid = (triton.cdiv(n_rows, _BLOCK_T), triton.cdiv(n_cols, _BLOCK_C))
        _short_conv_fwd_kernel[grid](
            x,
            weight,
            mask_arg,
            positions_arg,
            out,
            n_rows,
            seq_len,
            n_cols,
            has_mask,
            has_positions,
            divisor,
            KERNEL_SIZE=weight.shape[-1],
            BLOCK_T=_BLOCK_T,
            BLOCK_C=_BLOCK_C,
        )
        ctx.save_for_backward(x, weight, mask, positions)
        ctx.divisor = divisor
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, mask, positions = ctx.saved_tensors
        seq_len, n_cols = x.shape[-2:]
        n_rows = x.numel() // n_cols
        kernel_size = weight.shape[-1]
        weight_grad = ctx.needs_input_grad[1]
        row_programs, row_tiles = _row_grid(n_rows, weight_grad)
        grad_x = torch.empty_like(x)
        partials = (
            torch.empty(row_programs, n_cols, kernel_size, device=x.device, dtype=torch.float32)
            if weight_grad
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )
        has_mask, mask_arg = _flag_and_pointer(mask, torch.float32, x.device)
        has_positions, positions_arg = _flag_and_pointer(positions, torch.int64, x.device)
        _short_conv_bwd_kernel[(row_programs, triton.cdiv(n_cols, _BLOCK_C))](
            x,
            weight,
            mask_arg,
            positions_arg,
            grad_out.contiguous(),
            grad_x,
            partials,
            n_rows,
            seq_len,
            n_cols,
            has_mask,
            has_positions,
            ctx.divisor,
            row_tiles,
            KERNEL_SIZE=kernel_size,
            KERNEL_POW=triton.next_power_of_2(kernel_size),
            WEIGHT_GRAD=weight_grad,
            BLOCK_T=_BLOCK_T,
            BLOCK_C=_BLOCK_C,
        )
        return grad_x, partials.sum(0) if weight_grad else None, None, None, None


class _DynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, dynamic_weights, static_weight, mask, positions, num_heads, divisor):
        seq_len, n_cols = hidden_states.shape[-2:]
        x = hidden_states.contiguous()
        dynamic = dynamic_weights.contiguous()
        n_rows = x.numel() // n_cols
        kernel_size = static_weight.shape[0]
        head_dim = n_cols // num_heads
        out = torch.empty_like(x)
        has_mask, mask_arg = _flag_and_pointer(mask, torch.float32, x.device)
        has_positions, positions_arg = _flag_and_pointer(positions, torch.int64, x.device)
        _dynamic_conv_fwd_kernel[(triton.cdiv(n_rows, _BLOCK_T), num_heads)](
            x,
            dynamic,
            static_weight,
            mask_arg,
            positions_arg,
            out,
            n_rows,
            seq_len,
            num_heads,
            head_dim,
            has_mask,
            has_positions,
            divisor,
            KERNEL_SIZE=kernel_size,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=triton.next_power_of_2(head_dim),
        )
        ctx.save_for_backward(x, dynamic, static_weight, mask, positions)
        ctx.num_heads, ctx.divisor = num_heads, divisor
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, dynamic, static_weight, mask, positions = ctx.saved_tensors
        seq_len, n_cols = x.shape[-2:]
        n_rows = x.numel() // n_cols
        kernel_size = static_weight.shape[0]
        head_dim = n_cols // ctx.num_heads
        weight_grad = ctx.needs_input_grad[2]
        row_programs, row_tiles = _row_grid(n_rows, weight_grad)
        grad_x = torch.empty_like(x)
        grad_dynamic = torch.empty_like(dynamic)
        partials = (
            torch.empty(row_programs, kernel_size, n_cols, device=x.device, dtype=torch.float32)
            if weight_grad
            else torch.empty(1, device=x.device, dtype=torch.float32)
        )
        has_mask, mask_arg = _flag_and_pointer(mask, torch.float32, x.device)
        has_positions, positions_arg = _flag_and_pointer(positions, torch.int64, x.device)
        _dynamic_conv_bwd_kernel[(row_programs, ctx.num_heads)](
            x,
            dynamic,
            static_weight,
            mask_arg,
            positions_arg,
            grad_out.contiguous(),
            grad_x,
            grad_dynamic,
            partials,
            n_rows,
            seq_len,
            ctx.num_heads,
            head_dim,
            has_mask,
            has_positions,
            ctx.divisor,
            row_tiles,
            KERNEL_SIZE=kernel_size,
            KERNEL_POW=triton.next_power_of_2(kernel_size),
            WEIGHT_GRAD=weight_grad,
            BLOCK_T=_BLOCK_T,
            BLOCK_D=triton.next_power_of_2(head_dim),
        )
        grad_static = partials.sum(0) if weight_grad else None
        return grad_x, grad_dynamic, grad_static, None, None, None, None


def short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor | None,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """``(x + causal_conv(x * mask)) / sqrt(K + 1)`` over a ``[batch, seq, channels]`` input, at its dtype: an fp32
    ``[channels, K]`` depthwise ``weight`` whose last tap weights the current token, a ``[batch, seq]`` fp32 ``mask``
    or None, and ``positions``, one row's document positions, whose taps stop at each document start, or None.
    Gradients reach the input and a weight that requires one. CUDA only."""
    return _ShortConvolution.apply(hidden_states, weight, mask, positions, (weight.shape[-1] + 1) ** 0.5)


def dynamic_short_convolution(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    mask: torch.Tensor | None,
    positions: torch.Tensor | None,
) -> torch.Tensor:
    """``(x + sum_lag W[lag] * (x * mask)[t - lag]) / sqrt(2K + 1)`` over a ``[batch, seq, channels]`` input, at its
    dtype, ``W[lag]`` the fp32 ``[K, channels]`` static weight plus the ``[batch, seq, num_heads * K]`` per-token
    weights shared within each head (lag 0 the current token). ``mask`` and ``positions`` as
    :func:`short_convolution`. Gradients reach the input, the per-token weights and a static weight that requires one.
    CUDA only."""
    kernel_size = static_weight.shape[0]
    return _DynamicShortConvolution.apply(
        hidden_states, dynamic_weights, static_weight, mask, positions, num_heads, (2 * kernel_size + 1) ** 0.5
    )


def warm_short_convolution_kernels(
    device: torch.device,
    channels: int,
    kernel_size: int,
    dtype: torch.dtype,
    *,
    num_heads: int | None = None,
    dynamic_dtype: torch.dtype | None = None,
) -> None:
    """Compile the forward and both backwards (with and without the weight gradient) of one convolution layout, the
    dynamic one when ``num_heads`` is given, by running them on two tokens. Rank-local."""
    x = torch.zeros(1, 2, channels, device=device, dtype=dtype, requires_grad=True)
    for weight_grad in (False, True):
        if num_heads is None:
            weight = torch.zeros(channels, kernel_size, device=device, requires_grad=weight_grad)
            out = short_convolution(x, weight, None, None)
        else:
            weight = torch.zeros(kernel_size, channels, device=device, requires_grad=weight_grad)
            dynamic = torch.zeros(
                1, 2, num_heads * kernel_size, device=device, dtype=dynamic_dtype, requires_grad=True
            )
            out = dynamic_short_convolution(x, dynamic, weight, num_heads, None, None)
        out.sum().backward()
