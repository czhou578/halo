"""Inkling 2's attention residual as one Triton kernel per direction: learned queries attend over the unweighted
RMS-normed finished block states and the partial block, with the norm, scores, softmax over the blocks and weighted
sum in registers. The forward reads each state once and the backward twice, recomputing from the saved inputs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# Rows one program runs in turn, loading its queries once.
_ROWS_PER_PROGRAM = 4


def uses_attention_residual_kernel() -> bool:
    """``HALO_ATTENTION_RESIDUAL_KERNEL``, read per call so a test or an A/B toggles it without reinstalling."""
    return env_flag("HALO_ATTENTION_RESIDUAL_KERNEL", True)


def _launch(n_rows: int, hidden: int, n_queries: int) -> tuple[tuple[int], dict]:
    """Keyed on the hidden size and the query count alone, so a load-time warm-up compiles what every step runs."""
    block = triton.next_power_of_2(hidden)
    queries = triton.next_power_of_2(n_queries)
    num_warps = min(16, max(8, queries * block // 1024))
    tile = {"BLOCK": block, "QUERIES": queries, "ROWS": _ROWS_PER_PROGRAM, "num_warps": num_warps}
    return (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),), tile


@triton.jit
def _load_state(blocks_ptr, partial_ptr, row, state, n_blocks, n_cols, stride_row, stride_state, cols, col_mask):
    """State ``state`` of ``row`` in fp32: a finished block below ``n_blocks``, the partial block at it, zeros past.
    ``state`` is widened to int64 like ``row``, since a strided stack of long rows passes 2**31 elements."""
    state = tl.cast(state, tl.int64)
    block = tl.load(
        blocks_ptr + row * stride_row + state * stride_state + cols, mask=col_mask & (state < n_blocks), other=0.0
    )
    partial = tl.load(partial_ptr + row * n_cols + cols, mask=col_mask & (state == n_blocks), other=0.0)
    return block.to(tl.float32) + partial.to(tl.float32)


@triton.jit
def _normed_scores(x, queries, n_cols, eps, scale):
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    normed = x * rstd
    return normed, rstd, tl.sum(queries * normed[None, :], axis=1) * scale


# The row and block counts change with every step and layer; specialized, a count of 1 would compile its own binary.
@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _attention_residual_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    n_rows,
    n_blocks,
    n_queries,
    n_cols,
    stride_row,
    stride_state,
    eps,
    scale,
    BLOCK: tl.constexpr,
    QUERIES: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    col_mask = cols < n_cols
    query_index = tl.arange(0, QUERIES)
    tile = query_index[:, None] * n_cols + cols[None, :]
    tile_mask = (query_index[:, None] < n_queries) & col_mask[None, :]
    queries = tl.load(queries_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32)
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            running_max = tl.full((QUERIES,), float("-inf"), tl.float32)
            total = tl.zeros((QUERIES,), tl.float32)
            acc = tl.zeros((QUERIES, BLOCK), tl.float32)
            x = _load_state(
                blocks_ptr, partial_ptr, row, 0, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
            )
            # Online softmax over the states, the next state's load issued before this one's reductions.
            for state in range(n_blocks + 1):
                x_next = _load_state(
                    blocks_ptr, partial_ptr, row, state + 1, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
                )
                normed, _, logits = _normed_scores(x, queries, n_cols, eps, scale)
                new_max = tl.maximum(running_max, logits)
                decay = tl.exp(running_max - new_max)
                weight = tl.exp(logits - new_max)
                total = total * decay + weight
                acc = acc * decay[:, None] + weight[:, None] * normed[None, :]
                running_max = new_max
                x = x_next
            tl.store(out_ptr + row * n_queries * n_cols + tile, acc / total[:, None], mask=tile_mask)


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _attention_residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    grad_out_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    n_rows,
    n_blocks,
    n_queries,
    n_cols,
    stride_row,
    stride_state,
    eps,
    scale,
    BLOCK: tl.constexpr,
    QUERIES: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    col_mask = cols < n_cols
    query_index = tl.arange(0, QUERIES)
    tile = query_index[:, None] * n_cols + cols[None, :]
    tile_mask = (query_index[:, None] < n_queries) & col_mask[None, :]
    queries = tl.load(queries_ptr + tile, mask=tile_mask, other=0.0).to(tl.float32)
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            grad_out = tl.load(grad_out_ptr + row * n_queries * n_cols + tile, mask=tile_mask, other=0.0)
            grad_out = grad_out.to(tl.float32)
            # First pass: the softmax's max and total, and sum_s exp(logit_s - max) * (grad_out . normed_s).
            running_max = tl.full((QUERIES,), float("-inf"), tl.float32)
            total = tl.zeros((QUERIES,), tl.float32)
            weighted_dot = tl.zeros((QUERIES,), tl.float32)
            x = _load_state(
                blocks_ptr, partial_ptr, row, 0, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
            )
            for state in range(n_blocks + 1):
                x_next = _load_state(
                    blocks_ptr, partial_ptr, row, state + 1, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
                )
                normed, _, logits = _normed_scores(x, queries, n_cols, eps, scale)
                dot = tl.sum(grad_out * normed[None, :], axis=1)
                new_max = tl.maximum(running_max, logits)
                decay = tl.exp(running_max - new_max)
                weight = tl.exp(logits - new_max)
                total = total * decay + weight
                weighted_dot = weighted_dot * decay + weight * dot
                running_max = new_max
                x = x_next
            # grad_out . out, the softmax backward's correction term.
            delta = weighted_dot / total
            # Second pass: each state's gradient through the weighted sum, the scores and the norm.
            x = _load_state(
                blocks_ptr, partial_ptr, row, 0, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
            )
            for state in range(n_blocks + 1):
                x_next = _load_state(
                    blocks_ptr, partial_ptr, row, state + 1, n_blocks, n_cols, stride_row, stride_state, cols, col_mask
                )
                normed, rstd, logits = _normed_scores(x, queries, n_cols, eps, scale)
                probs = tl.exp(logits - running_max) / total
                dot = tl.sum(grad_out * normed[None, :], axis=1)
                grad_logits = probs * (dot - delta) * scale
                grad_normed = tl.sum(probs[:, None] * grad_out + grad_logits[:, None] * queries, axis=0)
                grad_x = rstd * (grad_normed - normed * (tl.sum(grad_normed * normed, axis=0) / n_cols))
                tl.store(
                    grad_blocks_ptr + (row * n_blocks + state) * n_cols + cols,
                    grad_x,
                    mask=col_mask & (state < n_blocks),
                )
                tl.store(grad_partial_ptr + row * n_cols + cols, grad_x, mask=col_mask & (state == n_blocks))
                x = x_next


def _as_rows(t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(shape)


def _addressable(t: torch.Tensor) -> torch.Tensor:
    """``t``, or one element of its dtype where it is empty: an empty CUDA tensor has no address to pass."""
    return t if t.numel() else t.new_empty((1,))


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_block_states, queries, eps):
        hidden = partial_block_states.shape[-1]
        n_rows, n_blocks, n_queries = partial_block_states.numel() // hidden, block_states.shape[-2], queries.shape[0]
        blocks = _as_rows(block_states, (n_rows, n_blocks, hidden))
        partial = partial_block_states.reshape(n_rows, hidden).contiguous()
        queries = queries.contiguous()
        out = torch.empty((n_rows, n_queries, hidden), device=partial.device, dtype=torch.float32)
        grid, tile = _launch(n_rows, hidden, n_queries)
        _attention_residual_fwd_kernel[grid](
            _addressable(blocks),
            partial,
            queries,
            out,
            n_rows,
            n_blocks,
            n_queries,
            hidden,
            blocks.stride(0),
            blocks.stride(1),
            eps,
            hidden**-0.5,
            **tile,
        )
        ctx.save_for_backward(blocks, partial, queries)
        ctx.eps = eps
        ctx.shapes = block_states.shape, partial_block_states.shape
        return out.view(*partial_block_states.shape[:-1], n_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        blocks, partial, queries = ctx.saved_tensors
        n_rows, n_blocks, hidden = blocks.shape
        n_queries = queries.shape[0]
        grad_blocks = torch.empty(blocks.shape, device=blocks.device, dtype=blocks.dtype)
        grad_partial = torch.empty_like(partial)
        grid, tile = _launch(n_rows, hidden, n_queries)
        _attention_residual_bwd_kernel[grid](
            _addressable(blocks),
            partial,
            queries,
            grad_out.contiguous(),
            _addressable(grad_blocks),
            grad_partial,
            n_rows,
            n_blocks,
            n_queries,
            hidden,
            blocks.stride(0),
            blocks.stride(1),
            ctx.eps,
            hidden**-0.5,
            **tile,
        )
        block_shape, partial_shape = ctx.shapes
        return grad_blocks.view(block_shape), grad_partial.view(partial_shape), None, None


def attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` in fp32: each position's ``[queries, hidden]`` queries attend, at scale
    ``hidden ** -0.5``, over its ``[..., blocks, hidden]`` block states and ``[..., hidden]`` partial block, each
    normed as ``x * rsqrt(mean(x ** 2) + eps)`` in fp32. Gradients reach both state inputs, at their own dtypes, and
    never the queries, which the caller keeps frozen. CUDA only; raises ``ValueError`` on an empty partial block or
    mismatched shapes."""
    hidden = partial_block_states.shape[-1]
    if partial_block_states.numel() == 0:
        raise ValueError("an empty partial block has no rows for the kernel; run the eager residual on it.")
    if block_states.shape[:-2] != partial_block_states.shape[:-1] or block_states.shape[-1] != hidden:
        raise ValueError(
            f"block states {tuple(block_states.shape)} do not stack with the partial block "
            f"{tuple(partial_block_states.shape)}: they share every leading dimension and the hidden size."
        )
    if queries.dim() != 2 or queries.shape[-1] != hidden:
        raise ValueError(f"queries {tuple(queries.shape)} are not [num_queries, {hidden}].")
    return _AttentionResidual.apply(block_states, partial_block_states, queries.float(), float(eps))


def warm_attention_residual_kernels(
    device: torch.device,
    hidden: int,
    n_queries: int,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    eps: float,
) -> None:
    """Compile the forward and backward for one residual layout by running them on one row. Rank-local."""
    blocks = torch.zeros(1, 1, hidden, device=device, dtype=block_dtype, requires_grad=True)
    partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
    queries = torch.zeros(n_queries, hidden, device=device)
    out = attention_residual(blocks, partial, queries, eps)
    torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
