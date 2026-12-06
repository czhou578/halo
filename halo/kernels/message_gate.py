"""Inkling-2-Mini's message gate, ``(1 - tanh(f)) * hidden + tanh(g) * message`` with ``[f, g]`` two projections of
``down_proj([rms(hidden), rms(message)])``, as two Triton kernels per direction around the matmuls, which stay on
cuBLAS. The first norms both inputs in fp32 and writes ``down_proj``'s input at its dtype; the second takes the
projections' pre-activations through ``tanh`` and the gated combine. Each backward recomputes from the saved inputs:
the norms' scales and the ``tanh`` values, so no fp32 copy of a normed or gated state is held for it."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

# Rows one program runs in turn.
_ROWS_PER_PROGRAM = 4


def uses_message_gate_kernel() -> bool:
    """``HALO_MESSAGE_GATE_KERNEL``, read per call so a test or an A/B toggles it without reinstalling."""
    return env_flag("HALO_MESSAGE_GATE_KERNEL", True)


def _launch(n_rows: int, hidden: int) -> tuple[tuple[int], dict]:
    """Keyed on the hidden size alone, so a load-time warm-up compiles what every step runs."""
    block = triton.next_power_of_2(hidden)
    tile = {"BLOCK": block, "ROWS": _ROWS_PER_PROGRAM, "num_warps": min(16, max(4, block // 512))}
    return (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),), tile


# Row counts and row strides change with every step and layer; specialized, a count of 1 or a stride divisible by 16
# would compile its own binary.
@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _gate_input_fwd_kernel(
    hidden_ptr,
    message_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_hidden,
    stride_message,
    eps,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
            message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
            hidden_rstd = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / n_cols + eps)
            message_rstd = tl.rsqrt(tl.sum(message * message, axis=0) / n_cols + eps)
            out = out_ptr + row * 2 * n_cols + cols
            tl.store(out, (hidden * hidden_rstd).to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(out + n_cols, (message * message_rstd).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_backward(x, grad_normed, n_cols, eps):
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    normed = x * rstd
    return rstd * (grad_normed - normed * (tl.sum(grad_normed * normed, axis=0) / n_cols))


@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _gate_input_bwd_kernel(
    hidden_ptr,
    message_ptr,
    grad_out_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    n_rows,
    n_cols,
    stride_hidden,
    stride_message,
    eps,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            grad = grad_out_ptr + row * 2 * n_cols + cols
            grad_hidden = tl.load(grad, mask=mask, other=0.0).to(tl.float32)
            grad_message = tl.load(grad + n_cols, mask=mask, other=0.0).to(tl.float32)
            hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
            message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                grad_hidden_ptr + row * n_cols + cols,
                _norm_backward(hidden, grad_hidden, n_cols, eps).to(grad_hidden_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                grad_message_ptr + row * n_cols + cols,
                _norm_backward(message, grad_message, n_cols, eps).to(grad_message_ptr.dtype.element_ty),
                mask=mask,
            )


@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _gate_output_fwd_kernel(
    preact_ptr,
    hidden_ptr,
    message_ptr,
    out_ptr,
    n_rows,
    n_cols,
    stride_hidden,
    stride_message,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            preact = preact_ptr + row * 2 * n_cols + cols
            forget = tanh(tl.load(preact, mask=mask, other=0.0).to(tl.float32))
            gain = tanh(tl.load(preact + n_cols, mask=mask, other=0.0).to(tl.float32))
            hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
            message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + row * n_cols + cols, (1 - forget) * hidden + gain * message, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _gate_output_bwd_kernel(
    preact_ptr,
    hidden_ptr,
    message_ptr,
    grad_out_ptr,
    grad_preact_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    n_rows,
    n_cols,
    stride_hidden,
    stride_message,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    for r in range(ROWS):
        row = row0 + r
        if row < n_rows:
            preact = preact_ptr + row * 2 * n_cols + cols
            forget = tanh(tl.load(preact, mask=mask, other=0.0).to(tl.float32))
            gain = tanh(tl.load(preact + n_cols, mask=mask, other=0.0).to(tl.float32))
            hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
            message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
            grad = tl.load(grad_out_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
            grad_preact = grad_preact_ptr + row * 2 * n_cols + cols
            element = grad_preact_ptr.dtype.element_ty
            tl.store(grad_preact, (-grad * hidden * (1 - forget * forget)).to(element), mask=mask)
            tl.store(grad_preact + n_cols, (grad * message * (1 - gain * gain)).to(element), mask=mask)
            tl.store(
                grad_hidden_ptr + row * n_cols + cols,
                (grad * (1 - forget)).to(grad_hidden_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                grad_message_ptr + row * n_cols + cols, (grad * gain).to(grad_message_ptr.dtype.element_ty), mask=mask
            )


def _rows(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``t`` and the stride between its rows, read in place where its leading dimensions collapse to one stride and its
    last is dense, as a hidden state handed over as a slice of a stack is; else a contiguous copy."""
    hidden = t.shape[-1]
    lead = [(size, stride) for size, stride in zip(t.shape[:-1], t.stride()[:-1], strict=True) if size > 1]
    dense = t.stride()[-1] == 1 or hidden == 1
    if not dense or any(outer != inner * size for (_, outer), (size, inner) in zip(lead, lead[1:], strict=False)):
        return t.contiguous(), hidden
    return t, lead[-1][1] if lead else hidden


class _GateInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps, out_dtype):
        width = hidden_states.shape[-1]
        hidden_states, stride_hidden = _rows(hidden_states)
        message, stride_message = _rows(message)
        n_rows = hidden_states.numel() // width
        out = torch.empty((*hidden_states.shape[:-1], 2 * width), device=hidden_states.device, dtype=out_dtype)
        grid, tile = _launch(n_rows, width)
        _gate_input_fwd_kernel[grid](
            hidden_states, message, out, n_rows, width, stride_hidden, stride_message, eps, **tile
        )
        ctx.save_for_backward(hidden_states, message)
        ctx.eps = eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # The strides are read off the saved tensors: a saved-tensor hook may hand back contiguous copies.
        hidden_states, stride_hidden = _rows(ctx.saved_tensors[0])
        message, stride_message = _rows(ctx.saved_tensors[1])
        width = hidden_states.shape[-1]
        n_rows = hidden_states.numel() // width
        grad_hidden = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
        grad_message = torch.empty(message.shape, device=message.device, dtype=message.dtype)
        grid, tile = _launch(n_rows, width)
        _gate_input_bwd_kernel[grid](
            hidden_states,
            message,
            grad_out.contiguous(),
            grad_hidden,
            grad_message,
            n_rows,
            width,
            stride_hidden,
            stride_message,
            ctx.eps,
            **tile,
        )
        return grad_hidden, grad_message, None, None


class _GateOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, preact, hidden_states, message):
        width = hidden_states.shape[-1]
        preact = preact.contiguous()
        hidden_states, stride_hidden = _rows(hidden_states)
        message, stride_message = _rows(message)
        n_rows = hidden_states.numel() // width
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        grid, tile = _launch(n_rows, width)
        _gate_output_fwd_kernel[grid](
            preact, hidden_states, message, out, n_rows, width, stride_hidden, stride_message, **tile
        )
        ctx.save_for_backward(preact, hidden_states, message)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        preact = ctx.saved_tensors[0].contiguous()
        hidden_states, stride_hidden = _rows(ctx.saved_tensors[1])
        message, stride_message = _rows(ctx.saved_tensors[2])
        width = hidden_states.shape[-1]
        n_rows = hidden_states.numel() // width
        grad_preact = torch.empty_like(preact)
        grad_hidden = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=hidden_states.dtype)
        grad_message = torch.empty(message.shape, device=message.device, dtype=message.dtype)
        grid, tile = _launch(n_rows, width)
        _gate_output_bwd_kernel[grid](
            preact,
            hidden_states,
            message,
            grad_out.contiguous(),
            grad_preact,
            grad_hidden,
            grad_message,
            n_rows,
            width,
            stride_hidden,
            stride_message,
            **tile,
        )
        return grad_preact, grad_hidden, grad_message


def _validate_inputs(hidden_states: torch.Tensor, message: torch.Tensor) -> None:
    """Raise unless the hidden state and the message share one non-empty shape."""
    if hidden_states.shape != message.shape:
        raise ValueError(f"hidden states {tuple(hidden_states.shape)} and message {tuple(message.shape)} differ.")
    if hidden_states.numel() == 0:
        raise ValueError("an empty hidden state has no rows for the kernel; run the eager gate on it.")


def message_gate_input(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``[..., 2 * hidden]`` at ``out_dtype``: ``cat([rms(hidden_states), rms(message)])``, each normed in fp32 as
    ``x * rsqrt(mean(x ** 2) + eps)``. Gradients reach both inputs at their own dtypes. CUDA only."""
    _validate_inputs(hidden_states, message)
    return _GateInput.apply(hidden_states, message, float(eps), out_dtype)


def message_gate_output(preact: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """``(1 - tanh(f)) * hidden_states + tanh(g) * message`` in fp32, where ``preact`` is ``[..., 2 * hidden]``,
    ``f`` its first half and ``g`` its second. Gradients reach all three inputs at their own dtypes. CUDA only."""
    _validate_inputs(hidden_states, message)
    if preact.shape != (*hidden_states.shape[:-1], 2 * hidden_states.shape[-1]):
        raise ValueError(f"pre-activations {tuple(preact.shape)} are not [..., 2 * {hidden_states.shape[-1]}].")
    return _GateOutput.apply(preact, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device,
    hidden: int,
    hidden_dtype: torch.dtype,
    message_dtype: torch.dtype,
    projection_dtype: torch.dtype,
    eps: float,
) -> None:
    """Compile both kernels' forward and backward for one dtype layout by running them on one row. Rank-local."""
    hidden_states = torch.zeros(1, hidden, device=device, dtype=hidden_dtype, requires_grad=True)
    message = torch.zeros(1, hidden, device=device, dtype=message_dtype, requires_grad=True)
    gate_input = message_gate_input(hidden_states, message, eps, projection_dtype)
    torch.autograd.grad(gate_input, (hidden_states, message), torch.ones_like(gate_input))
    preact = torch.zeros(1, 2 * hidden, device=device, dtype=projection_dtype, requires_grad=True)
    out = message_gate_output(preact, hidden_states, message)
    torch.autograd.grad(out, (preact, hidden_states, message), torch.ones_like(out))
