"""Inkling 2's per-head norms of its attention projections, the L2 clip (with a learned scale and a log-position scale)
and the unweighted RMS norm, as one Triton kernel per direction. Each reads a head vector once, keeps the fp32 math
in registers, rounds where upstream's ops round, and writes its output in the run dtype, optionally heads-major so the
attention's ``contiguous()`` copy is a no-op."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.env import env_flag

_L2_CLIP = 0
_RMS = 1
# Elements one program holds per tensor.
_TILE_ELEMENTS = 4096


def uses_head_norm_kernel() -> bool:
    """``HALO_HEAD_NORM_KERNEL``, read per call so a test or an A/B toggles it without reinstalling."""
    return env_flag("HALO_HEAD_NORM_KERNEL", True)


@dataclass(frozen=True)
class HeadNorm:
    """One norm over the last axis of ``[batch, seq, heads, width]`` states. ``bound`` is the clip threshold or the RMS
    eps; ``log_alpha`` and ``log_n_floor`` scale each token's clipped vector by
    ``1 + log_alpha * log(max((position + 1) / log_n_floor, 1))``."""

    kind: int
    bound: float
    log_alpha: float | None = None
    log_n_floor: float = 1.0

    @classmethod
    def l2_clip(cls, threshold: float, log_alpha: float | None = None, log_n_floor: float = 1.0) -> HeadNorm:
        """``x * min(threshold / (|x| + 1e-6), 1)``, the vector first multiplied by a ``[heads, width]`` scale when
        the call passes one, then by the log-position scale when ``log_alpha`` is set, rounded to the input dtype
        in between as upstream's ``LogScaledL2Clip`` does."""
        return cls(_L2_CLIP, float(threshold), None if log_alpha is None else float(log_alpha), float(log_n_floor))

    @classmethod
    def rms(cls, eps: float) -> HeadNorm:
        """``x * rsqrt(mean(x ** 2) + eps)``, unweighted."""
        return cls(_RMS, float(eps))

    def __call__(
        self,
        states: torch.Tensor,
        scale: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        *,
        heads_major: bool = False,
    ) -> torch.Tensor:
        """``[batch, seq, heads, width]`` in ``states``' dtype, laid out as ``[batch, heads, seq, width]`` under
        ``heads_major``. CUDA only. The gradient reaches ``states`` alone: ``scale`` must be frozen."""
        if self.kind == _RMS and scale is not None:
            raise ValueError("the unweighted RMS norm takes no scale.")
        if (self.log_alpha is None) != (position_ids is None):
            raise ValueError("position_ids go with a log-position scale, and only with one.")
        if scale is not None and scale.requires_grad:
            raise ValueError("the head-norm kernel computes no gradient of a trainable scale; run the module eagerly.")
        return _HeadNormFunction.apply(states, scale, position_ids, self, heads_major)


def _launch(width: int) -> tuple[int, dict]:
    block = max(16, triton.next_power_of_2(width))
    rows = max(1, _TILE_ELEMENTS // block)
    return rows, {"BLOCK_R": rows, "BLOCK_D": block, "WIDTH": width, "num_warps": 4, "enable_fp_fusion": False}


@triton.jit
def _row_offsets(row_start, n_rows, n_heads, seq_len, BLOCK_R: tl.constexpr):
    rows = row_start + tl.arange(0, BLOCK_R).to(tl.int64)
    head = rows % n_heads
    token = rows // n_heads
    return rows < n_rows, head, token // seq_len, token % seq_len


@triton.jit
def _forward_terms(
    x,
    scale_ptr,
    pos_ptr,
    head,
    batch,
    seq,
    row_mask,
    mask,
    cols,
    pos_stride_b,
    pos_stride_s,
    bound,
    log_alpha,
    inv_n_floor,
    KIND: tl.constexpr,
    SCALED: tl.constexpr,
    LOG_SCALED: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """``(h, factor, inv, ratio, tau, y)``: the scaled fp32 input, its per-row factor (the clamped clip ratio or the
    RMS rsqrt), ``1 / (|h| + 1e-6)`` and the unclamped ratio of a clip, the log-position scale and the output before
    the last rounding. Upstream's ``threshold / (norm + 1e-6)`` is a reciprocal times the threshold in torch."""
    h = x
    if SCALED:
        h = h * tl.load(scale_ptr + head[:, None] * WIDTH + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    square_sum = tl.sum(h * h, axis=1)
    if KIND == 0:
        inv = tl.math.div_rn(tl.full(square_sum.shape, 1.0, tl.float32), tl.sqrt_rn(square_sum) + 1e-6)
        ratio = inv * bound
        factor = tl.minimum(ratio, 1.0)
    else:
        inv = square_sum
        ratio = square_sum
        factor = tl.rsqrt(square_sum * (1.0 / WIDTH) + bound)
    y = h * factor[:, None]
    tau = factor
    if LOG_SCALED:
        positions = tl.load(pos_ptr + batch * pos_stride_b + seq * pos_stride_s, mask=row_mask, other=0)
        tau = 1.0 + log_alpha * libdevice.log(tl.maximum((positions + 1).to(tl.float32) * inv_n_floor, 1.0))
    return h, factor, inv, ratio, tau, y


# Every count and stride changes with the step's shape, and a stride in units of WIDTH may be 1 or a multiple of 16;
# specialized, either would compile a binary mid-run. The scale and position pointers may sit off a 16-byte boundary
# (a view into an FSDP2 all-gather buffer, a sliced position row).
@triton.jit(
    do_not_specialize=[
        "scale_ptr",
        "pos_ptr",
        "n_rows",
        "n_heads",
        "seq_len",
        "x_stride_b",
        "x_stride_s",
        "x_stride_h",
        "out_stride_b",
        "out_stride_s",
        "out_stride_h",
        "pos_stride_b",
        "pos_stride_s",
    ]
)
def _head_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    pos_ptr,
    n_rows,
    n_heads,
    seq_len,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    out_stride_b,
    out_stride_s,
    out_stride_h,
    pos_stride_b,
    pos_stride_s,
    bound,
    log_alpha,
    inv_n_floor,
    KIND: tl.constexpr,
    SCALED: tl.constexpr,
    LOG_SCALED: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_mask, head, batch, seq = _row_offsets(
        tl.program_id(0).to(tl.int64) * BLOCK_R, n_rows, n_heads, seq_len, BLOCK_R
    )
    cols = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] & (cols < WIDTH)[None, :]
    x_rows = (batch * x_stride_b + seq * x_stride_s + head * x_stride_h) * WIDTH
    x = tl.load(x_ptr + x_rows[:, None] + cols[None, :], mask=mask, other=0.0)
    _, _, _, _, tau, y = _forward_terms(
        x.to(tl.float32),
        scale_ptr,
        pos_ptr,
        head,
        batch,
        seq,
        row_mask,
        mask,
        cols,
        pos_stride_b,
        pos_stride_s,
        bound,
        log_alpha,
        inv_n_floor,
        KIND,
        SCALED,
        LOG_SCALED,
        WIDTH,
    )
    if LOG_SCALED:
        y = y.to(x.dtype).to(tl.float32) * tau[:, None]
    out_rows = (batch * out_stride_b + seq * out_stride_s + head * out_stride_h) * WIDTH
    tl.store(out_ptr + out_rows[:, None] + cols[None, :], y.to(x.dtype), mask=mask)


@triton.jit(
    do_not_specialize=[
        "scale_ptr",
        "pos_ptr",
        "n_rows",
        "n_heads",
        "seq_len",
        "x_stride_b",
        "x_stride_s",
        "x_stride_h",
        "grad_stride_b",
        "grad_stride_s",
        "grad_stride_h",
        "pos_stride_b",
        "pos_stride_s",
    ]
)
def _head_norm_bwd_kernel(
    x_ptr,
    grad_ptr,
    dx_ptr,
    scale_ptr,
    pos_ptr,
    n_rows,
    n_heads,
    seq_len,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    grad_stride_b,
    grad_stride_s,
    grad_stride_h,
    pos_stride_b,
    pos_stride_s,
    bound,
    log_alpha,
    inv_n_floor,
    KIND: tl.constexpr,
    SCALED: tl.constexpr,
    LOG_SCALED: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_R
    row_mask, head, batch, seq = _row_offsets(row_start, n_rows, n_heads, seq_len, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] & (cols < WIDTH)[None, :]
    x_rows = (batch * x_stride_b + seq * x_stride_s + head * x_stride_h) * WIDTH
    x = tl.load(x_ptr + x_rows[:, None] + cols[None, :], mask=mask, other=0.0)
    h, factor, inv, ratio, tau, _ = _forward_terms(
        x.to(tl.float32),
        scale_ptr,
        pos_ptr,
        head,
        batch,
        seq,
        row_mask,
        mask,
        cols,
        pos_stride_b,
        pos_stride_s,
        bound,
        log_alpha,
        inv_n_floor,
        KIND,
        SCALED,
        LOG_SCALED,
        WIDTH,
    )
    grad_rows = (batch * grad_stride_b + seq * grad_stride_s + head * grad_stride_h) * WIDTH
    grad = tl.load(grad_ptr + grad_rows[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if LOG_SCALED:
        # Upstream rounds the clipped vector to the input dtype before the log scale; its gradient rounds there too.
        grad = (grad * tau[:, None]).to(x.dtype).to(tl.float32)
    dot = tl.sum(grad * h, axis=1)
    if KIND == 0:
        # clamp(max=1) passes the gradient at the bound itself; 1 / u has the derivative -1 / u^2; the norm's is h / |h|,
        # zero at |h| = 0.
        norm = tl.sqrt_rn(tl.sum(h * h, axis=1))
        grad_norm = -(tl.where(ratio <= 1.0, dot, 0.0) * bound) * (inv * inv)
        coefficient = tl.where(norm == 0.0, 0.0, tl.math.div_rn(grad_norm, tl.where(norm == 0.0, 1.0, norm)))
    else:
        grad_mean_square = -0.5 * dot * (factor * factor * factor)
        coefficient = 2.0 * grad_mean_square * (1.0 / WIDTH)
    dh = grad * factor[:, None] + h * coefficient[:, None]
    if SCALED:
        dh = dh * tl.load(scale_ptr + head[:, None] * WIDTH + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    # dx is contiguous [batch, seq, heads, width].
    tl.store(dx_ptr + (row_start + tl.arange(0, BLOCK_R))[:, None] * WIDTH + cols[None, :], dh.to(x.dtype), mask=mask)


def _strides_in_width(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """``t`` (``[batch, seq, heads, width]``) and its first three strides in units of ``width``; copied contiguous
    when its rows are not whole, unit-stride vectors at multiples of the width."""
    width = t.shape[-1]
    if t.stride(-1) != 1 or any(stride % width for stride in t.stride()[:-1]):
        t = t.contiguous()
    return t, tuple(stride // width for stride in t.stride()[:-1])


def _position_args(position_ids: torch.Tensor | None, batch: int, seq_len: int, fallback: torch.Tensor):
    if position_ids is None:
        return fallback, 0, 0
    positions = position_ids.expand(batch, seq_len)
    return positions, positions.stride(0), positions.stride(1)


def _scalar_args(norm: HeadNorm) -> tuple[float, float, float]:
    log_alpha = 0.0 if norm.log_alpha is None else norm.log_alpha
    return norm.bound, log_alpha, 1.0 / norm.log_n_floor


def _constexpr_args(norm: HeadNorm, scale: torch.Tensor | None) -> dict:
    return {"KIND": norm.kind, "SCALED": scale is not None, "LOG_SCALED": norm.log_alpha is not None}


class _HeadNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, scale, position_ids, norm: HeadNorm, heads_major: bool):
        batch, seq_len, n_heads, width = states.shape
        x, x_strides = _strides_in_width(states)
        scale = None if scale is None else scale.contiguous()
        positions, pos_stride_b, pos_stride_s = _position_args(position_ids, batch, seq_len, x)
        if heads_major:
            out = torch.empty((batch, n_heads, seq_len, width), device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            out = torch.empty((batch, seq_len, n_heads, width), device=x.device, dtype=x.dtype)
        n_rows = batch * seq_len * n_heads
        rows, tile = _launch(width)
        _head_norm_fwd_kernel[(triton.cdiv(n_rows, rows),)](
            x,
            out,
            x if scale is None else scale,
            positions,
            n_rows,
            n_heads,
            seq_len,
            *x_strides,
            *(stride // width for stride in out.stride()[:-1]),
            pos_stride_b,
            pos_stride_s,
            *_scalar_args(norm),
            **_constexpr_args(norm, scale),
            **tile,
        )
        ctx.save_for_backward(x, scale, positions if position_ids is not None else None)
        ctx.norm = norm
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, scale, positions = ctx.saved_tensors
        batch, seq_len, n_heads, width = x.shape
        grad, grad_strides = _strides_in_width(grad_out)
        positions, pos_stride_b, pos_stride_s = _position_args(positions, batch, seq_len, x)
        dx = torch.empty((batch, seq_len, n_heads, width), device=x.device, dtype=x.dtype)
        n_rows = batch * seq_len * n_heads
        rows, tile = _launch(width)
        _head_norm_bwd_kernel[(triton.cdiv(n_rows, rows),)](
            x,
            grad,
            dx,
            x if scale is None else scale,
            positions,
            n_rows,
            n_heads,
            seq_len,
            *(stride // width for stride in x.stride()[:-1]),
            *grad_strides,
            pos_stride_b,
            pos_stride_s,
            *_scalar_args(ctx.norm),
            **_constexpr_args(ctx.norm, scale),
            **tile,
        )
        return dx, None, None, None, None


def warm_head_norm_kernels(
    device: torch.device,
    norm: HeadNorm,
    n_heads: int,
    width: int,
    dtype: torch.dtype,
    scale_dtype: torch.dtype | None,
) -> None:
    """Compile the forward and backward for one norm, width and pair of state and scale dtypes by running them on
    two tokens. Rank-local."""
    states = torch.zeros(1, 2, n_heads, width, device=device, dtype=dtype, requires_grad=True)
    scale = None if scale_dtype is None else torch.ones(n_heads, width, device=device, dtype=scale_dtype)
    positions = None if norm.log_alpha is None else torch.zeros(1, 2, device=device, dtype=torch.long)
    out = norm(states, scale, positions, heads_major=True)
    torch.autograd.grad(out, states, torch.ones_like(out))
