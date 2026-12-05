#!/usr/bin/env python
"""Inkling 2's fused attention residual kernel against the eager matmuls it replaces, at Inkling-2-Mini's width: the
block residual's one query and the message residual's four, every block count a Mini layer sees, bf16 and fp32 states
as the decoder hands them, outputs and both input gradients. A load-time warm-up leaves no step a kernel to compile,
the knob off and trainable queries run the matmuls."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import attention_residual
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    warm_inkling2_attention_residuals,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN = 2304  # Inkling-2-Mini
KNOB = "HALO_ATTENTION_RESIDUAL_KERNEL"
# Two rows of an odd length, so the last program runs a partial set of rows.
BATCH, TOKENS = 2, 1031
# Block states the decoder hands over: the finished blocks in the run dtype, the partial block in the run dtype (the
# attention input, the message residual) or fp32 (the MLP input, the final input after a block boundary).
DTYPE_PAIRS = ((torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.float32))
KERNELS = (attention_residual._attention_residual_fwd_kernel, attention_residual._attention_residual_bwd_kernel)


def _modules() -> tuple[torch.nn.Module, torch.nn.Module]:
    config = SimpleNamespace(
        hidden_size=HIDDEN, _attn_implementation="eager", loop_layer_index_start=6, loop_layer_index_end=18
    )
    block = loop_modeling.Inkling2LoopBlockAttentionResidual(config).to(DEV)
    message = loop_modeling.Inkling2LoopMessageAttentionResidual(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(0)
    for module in (block, message):
        # Trained queries score the blocks unevenly; std 2 gives softmax weights from near one-hot to near flat.
        torch.nn.init.normal_(module.query, std=2.0, generator=generator)
        module.query.requires_grad_(False)
    return block, message


def _forward(module, block_states, partial) -> torch.Tensor:
    if isinstance(module, loop_modeling.Inkling2LoopMessageAttentionResidual):
        return _message_attention_residual_forward(module, block_states, partial, 3)
    return torch.stack(_block_attention_residual_forward(module, block_states, partial))


def _probe(shape) -> torch.Tensor:
    return torch.randn(shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))


def _run(module, leaf, block_states, partial, knob: str) -> tuple[torch.Tensor, ...]:
    """``(output, gradient of the block states' leaf, partial gradient)`` under a fixed probe, the knob at ``knob``."""
    os.environ[KNOB] = knob
    try:
        leaf.grad = partial.grad = None
        out = _forward(module, block_states, partial)
        (out * _probe(out.shape)).sum().backward()
        leaf_grad = torch.zeros_like(leaf) if leaf.grad is None else leaf.grad.clone()
        return out.detach(), leaf_grad, partial.grad.clone()
    finally:
        os.environ.pop(KNOB)


def _reference(module, leaf, partial, lead: int) -> tuple[torch.Tensor, ...]:
    """:func:`_run`'s three tensors in fp64, from upstream's formula: an unweighted RMS norm over every state, scores at
    ``hidden ** -0.5`` and a softmax over the states."""
    leaf, partial = leaf.detach().double().requires_grad_(), partial.detach().double().requires_grad_()
    message = isinstance(module, loop_modeling.Inkling2LoopMessageAttentionResidual)
    queries = (module.query[3] if message else module.query.view(-1, HIDDEN)).double()
    stacked = torch.cat([leaf[..., lead:, :], partial.unsqueeze(-2)], dim=-2)
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + module.norm.eps)
    weights = (normed @ queries.T * HIDDEN**-0.5).softmax(dim=-2)
    out = weights.transpose(-1, -2) @ normed
    out = out if message else out.movedim(-2, 0)
    (out * _probe(out.shape)).sum().backward()
    return out.detach(), leaf.grad, partial.grad


def _states(n_blocks: int, block_dtype, partial_dtype, *, sliced: bool):
    """``(leaf, block states, partial block)``: the block states a view past two leading blocks of the leaf when
    ``sliced``, as the message residual reads the previous pass's blocks."""
    generator = torch.Generator(device=DEV).manual_seed(n_blocks)
    lead = 2 if sliced else 0
    # Per-block scales, so the norm matters.
    scales = torch.logspace(-1, 1, n_blocks + lead, device=DEV)[:, None]
    leaf = torch.randn(BATCH, TOKENS, n_blocks + lead, HIDDEN, device=DEV, generator=generator) * scales
    leaf = leaf.to(block_dtype).requires_grad_()
    partial = (torch.randn(BATCH, TOKENS, HIDDEN, device=DEV, generator=generator) * 3).to(partial_dtype)
    return leaf, leaf[..., lead:, :], partial.requires_grad_()


def check_matches_the_matmuls(module, n_blocks: int, block_dtype, partial_dtype, *, sliced: bool) -> None:
    """The kernel's output and gradients sit as close to an fp64 reference as the matmuls' do: both sum in fp32 in
    different orders, so neither matches the other bit for bit."""
    leaf, block_states, partial = _states(n_blocks, block_dtype, partial_dtype, sliced=sliced)
    apply = attention_residual._AttentionResidual.apply
    with patch.object(attention_residual._AttentionResidual, "apply", wraps=apply) as fused:
        kernel = _run(module, leaf, block_states, partial, "1")
        assert fused.call_count == 1, "the kernel did not run with the knob on"
        eager = _run(module, leaf, block_states, partial, "0")
        assert fused.call_count == 1, "the kernel ran with the knob off"
    reference = _reference(module, leaf, partial, 2 if sliced else 0)
    for name, got, want, exact in zip(("output", "block grad", "partial grad"), kernel, eager, reference, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape, name
        if not exact.numel():
            continue
        kernel_error = (got.double() - exact).abs().max().item()
        eager_error = (want.double() - exact).abs().max().item()
        floor = 1e-6 * exact.abs().max().item()
        log(f"    {name}: kernel {kernel_error:.2e}, matmuls {eager_error:.2e} off fp64")
        assert kernel_error <= 2 * eager_error + floor, f"{name}: kernel {kernel_error:.3g}, matmuls {eager_error:.3g}"
    if sliced:
        assert not kernel[1][..., :2, :].any(), "a gradient reached the blocks before the slice"


def _compiled_binaries(kernel) -> int:
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


def check_the_warmup_leaves_no_compile(block, message) -> None:
    """After the load-time warm-up, no row count, block count, slice or dtype pair a step brings compiles a binary."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    warm_inkling2_attention_residuals(torch.nn.ModuleList([block, message]))
    warm = [_compiled_binaries(kernel) for kernel in KERNELS]
    assert all(warm), "the warm-up compiled nothing"
    os.environ[KNOB] = "1"
    try:
        for tokens in (1, 17, TOKENS):
            for n_blocks in (1, 2, 5):
                for block_dtype, partial_dtype in DTYPE_PAIRS:
                    for module in (block, message):
                        _, states, partial = _states(n_blocks, block_dtype, partial_dtype, sliced=True)
                        partial = partial[:, :tokens].detach().requires_grad_()
                        _forward(module, states[:, :tokens], partial).sum().backward()
    finally:
        os.environ.pop(KNOB)
    assert [_compiled_binaries(kernel) for kernel in KERNELS] == warm, "a step compiled a binary after the warm-up"


def check_trainable_queries_run_the_matmuls(module) -> None:
    """The kernel computes no query gradient, so trainable queries take the matmuls and get theirs."""
    leaf, block_states, partial = _states(2, torch.bfloat16, torch.float32, sliced=False)
    module.query.requires_grad_(True)
    try:
        with patch.object(attention_residual._AttentionResidual, "apply", side_effect=AssertionError("kernel ran")):
            _run(module, leaf, block_states, partial, "1")
        assert module.query.grad is not None and module.query.grad.abs().sum() > 0
    finally:
        module.query.requires_grad_(False)
        module.query.grad = None


@gpu_test_main(exact_world_size=1, prefix="attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    block, message = _modules()
    for name, module, sliced in (("block", block, False), ("message", message, True)):
        # A Mini layer reads one to five finished blocks; Small's final input reads eight.
        for n_blocks in (0, 1, 2, 3, 5, 8):
            for block_dtype, partial_dtype in DTYPE_PAIRS:
                label = f"{name}[blocks={n_blocks},{str(block_dtype)[6:]},{str(partial_dtype)[6:]}]"
                record_check(
                    checks,
                    f"matches_the_matmuls_{label}",
                    lambda: check_matches_the_matmuls(module, n_blocks, block_dtype, partial_dtype, sliced=sliced),
                )
    record_check(checks, "warmup_leaves_no_compile", lambda: check_the_warmup_leaves_no_compile(block, message))
    record_check(checks, "trainable_block_queries", lambda: check_trainable_queries_run_the_matmuls(block))
    record_check(checks, "trainable_message_queries", lambda: check_trainable_queries_run_the_matmuls(message))
    log(f"  {sum(checks.values())}/{len(checks)} checks passed")
    return {"checks": checks}


if __name__ == "__main__":
    run()
