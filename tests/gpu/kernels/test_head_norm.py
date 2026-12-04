#!/usr/bin/env python
"""Inkling 2's fused head-norm kernel against the upstream modules it replaces, at Inkling-2-Mini's shapes: the query
clip of the sliding and full layers (learned scale, log-position scale), the key clip, the value RMS norm and the
relative logits' clips, through the patched projections with a trainable projection weight. Outputs and input gradients
sit as close to an fp64 reference as upstream's, the kernel writes the layout the attention reads, a load-time
warm-up leaves no step a kernel to compile, and the knob off or a trainable scale runs the modules."""

import copy
import os
from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import head_norm
from halo.models.families.inkling2 import (
    _head_norm,
    _key_value_projection_forward,
    _query_projection_forward,
    warm_inkling2_head_norms,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import INKLING2_MINI_ATTENTION
from tests.common.rank_log import log

DEV = "cuda"
KNOB = "HALO_HEAD_NORM_KERNEL"
# Two rows of an odd length, so the last program runs a partial set of rows; positions past log_scaling_n_floor, so
# the log-position scale is not 1.
BATCH, TOKENS = 2, 1031
POSITION_STARTS = (7900, 30000)
KERNELS = (head_norm._head_norm_fwd_kernel, head_norm._head_norm_bwd_kernel)


def _config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(**INKLING2_MINI_ATTENTION)


def _excite(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Projection weights that put head norms on both sides of the clip threshold, and learned scales off 1."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("scale"):
                param.copy_(torch.rand(param.shape, generator=generator) * 1.5 + 0.5)
            elif name == "linear.weight":
                param.normal_(std=0.04, generator=generator)
    for name, param in module.named_parameters():
        param.requires_grad_(name == "linear.weight")
    return module.to(DEV)


def _modules() -> dict[str, torch.nn.Module]:
    config = _config()
    heads, kv_heads, width = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    return {
        "query_sliding": _excite(
            loop_modeling.Inkling2LoopQueryProjection(config, heads, width, log_scaling=False), 0
        ),
        "query_full": _excite(loop_modeling.Inkling2LoopQueryProjection(config, heads, width, log_scaling=True), 1),
        "key": _excite(loop_modeling.Inkling2LoopKeyValueProjection(config, kv_heads, width, 0, 0, is_key=True), 2),
        "value": _excite(loop_modeling.Inkling2LoopKeyValueProjection(config, kv_heads, width, 0, 1, is_key=False), 3),
        "relative_sliding": _excite(loop_modeling.Inkling2LoopRelativePositionBias(config, heads, 1024, False), 4),
        "relative_full": _excite(loop_modeling.Inkling2LoopRelativePositionBias(config, heads, 1024, True), 5),
    }


def _project(module, hidden: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """The states each module hands the attention: ``[batch, heads, seq, width]`` for a projection, the normed
    ``[batch, seq, heads, d_rel]`` relative states for the relative logits."""
    if isinstance(module, loop_modeling.Inkling2LoopQueryProjection):
        return _query_projection_forward(module, hidden, position_ids)
    if isinstance(module, loop_modeling.Inkling2LoopKeyValueProjection):
        return _key_value_projection_forward(module, hidden)
    states = module.linear(hidden).view(*hidden.shape[:-1], module.num_heads, -1)
    return _head_norm(module.norm, states, position_ids)


def _inputs(dtype: torch.dtype, tokens: int = TOKENS, batch: int = BATCH):
    generator = torch.Generator(device=DEV).manual_seed(7)
    # Per-token scales, so some head vectors clip and some do not.
    scales = torch.logspace(-0.7, 0.7, tokens, device=DEV)[None, :, None]
    hidden = (
        torch.randn(batch, tokens, INKLING2_MINI_ATTENTION["hidden_size"], device=DEV, generator=generator) * scales
    ).to(dtype)
    starts = torch.tensor(POSITION_STARTS[:batch], device=DEV)[:, None]
    return hidden.requires_grad_(), starts + torch.arange(tokens, device=DEV)


def _probe(shape) -> torch.Tensor:
    return torch.randn(shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))


def _run(module, hidden, position_ids, knob: str) -> tuple[torch.Tensor, ...]:
    """``(output, hidden gradient, projection weight gradient)`` under a fixed probe, the knob at ``knob``."""
    os.environ[KNOB] = knob
    try:
        hidden.grad = module.linear.weight.grad = None
        out = _project(module, hidden, position_ids)
        (out.float() * _probe(out.shape)).sum().backward()
        return out.detach(), hidden.grad.clone(), module.linear.weight.grad.clone()
    finally:
        os.environ.pop(KNOB)


def _reference(module, hidden, position_ids) -> tuple[torch.Tensor, ...]:
    """:func:`_run`'s three tensors in fp64, through the upstream module on fp64 weights and inputs, on the CPU: the
    short convolution's CUDA kernel takes no fp64 weight."""
    module = copy.deepcopy(module).cpu().double()
    hidden, position_ids = hidden.detach().cpu().double().requires_grad_(), position_ids.cpu()
    if isinstance(module, loop_modeling.Inkling2LoopQueryProjection):
        out = module(hidden, position_ids)
    elif isinstance(module, loop_modeling.Inkling2LoopKeyValueProjection):
        out = module(hidden)
    else:
        out = module.norm(module.linear(hidden).view(*hidden.shape[:-1], module.num_heads, -1), position_ids)
    (out * _probe(out.shape).cpu()).sum().backward()
    return tuple(t.to(DEV) for t in (out.detach(), hidden.grad, module.linear.weight.grad))


def check_matches_upstream(module, dtype: torch.dtype) -> None:
    """The kernel's output and gradients sit as close to an fp64 reference as upstream's eager ops: the head norm sums
    in fp32 in another order, so a rounding may land one ulp apart. The projections' output comes out heads-major and
    contiguous, which the attention's ``contiguous()`` then leaves as is."""
    hidden, position_ids = _inputs(dtype)
    apply = head_norm._HeadNormFunction.apply
    with patch.object(head_norm._HeadNormFunction, "apply", wraps=apply) as fused:
        kernel = _run(module, hidden, position_ids, "1")
        assert fused.call_count == 1, "the kernel did not run with the knob on"
        eager = _run(module, hidden, position_ids, "0")
        assert fused.call_count == 1, "the kernel ran with the knob off"
    if not isinstance(module, loop_modeling.Inkling2LoopRelativePositionBias):
        assert kernel[0].is_contiguous(), "the projection's output is not heads-major"
    reference = _reference(module, hidden, position_ids)
    for name, got, want, exact in zip(("output", "hidden grad", "weight grad"), kernel, eager, reference, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape, name
        kernel_error = (got.double() - exact).abs().max().item()
        eager_error = (want.double() - exact).abs().max().item()
        floor = 1e-6 * exact.abs().max().item()
        same = (got == want).float().mean().item()
        log(f"    {name}: kernel {kernel_error:.2e}, upstream {eager_error:.2e} off fp64; {same:.4%} equal")
        assert kernel_error <= 2 * eager_error + floor, (
            f"{name}: kernel {kernel_error:.3g}, upstream {eager_error:.3g}"
        )
    # Upstream's clip passes the vector unchanged below the threshold: the kernel must clip the rest, not all or none.
    if isinstance(module.norm, loop_modeling.Inkling2LoopL2Clip):
        states = (
            module.sconv(module.linear(hidden), hidden)
            .view(BATCH, TOKENS, -1, INKLING2_MINI_ATTENTION["head_dim"])
            .float()
        )
        norms = torch.linalg.vector_norm(states, dim=-1)
        clipped = (norms > INKLING2_MINI_ATTENTION["qk_l2_clip_threshold"]).float().mean().item()
        assert 0.05 < clipped < 0.95, f"{clipped:.1%} of the key vectors clip: the probe misses one side"


def check_layouts(module, dtype: torch.dtype) -> None:
    """Strided states (a slice of a wider projection, the token-major layout a short convolution returns), a
    ``[1, seq]`` position row every batch row shares, and both output layouts give upstream's values."""
    hidden, position_ids = _inputs(dtype)
    wide = module.linear(hidden).detach()
    sliced = torch.cat([wide, wide], dim=-1).view(BATCH, TOKENS, -1, INKLING2_MINI_ATTENTION["head_dim"])[:, :, ::2]
    token_major = (
        wide.transpose(1, 2).contiguous().transpose(1, 2).view(BATCH, TOKENS, -1, INKLING2_MINI_ATTENTION["head_dim"])
    )
    shared = position_ids[:1]
    os.environ[KNOB] = "1"
    try:
        for states in (sliced, token_major):
            for heads_major in (False, True):
                out = _head_norm(module.norm, states, shared, heads_major=heads_major)
                expected = module.norm(states, shared)
                torch.testing.assert_close(out, expected, msg=lambda m, h=heads_major: f"heads_major={h}: {m}")
    finally:
        os.environ.pop(KNOB)


def _compiled_binaries(kernel) -> int:
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


def check_the_warmup_leaves_no_compile(modules) -> None:
    """After the load-time warm-up, no batch, length, head count, layout, position row or dtype a step brings compiles
    a binary."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    warm_inkling2_head_norms(torch.nn.ModuleList(modules.values()))
    warm = [_compiled_binaries(kernel) for kernel in KERNELS]
    assert all(warm), "the warm-up compiled nothing"
    os.environ[KNOB] = "1"
    try:
        for dtype in (torch.bfloat16, torch.float32):
            for batch, tokens in ((1, 1), (1, 17), (2, 129), (BATCH, TOKENS)):
                hidden, position_ids = _inputs(dtype, tokens, batch)
                for module in modules.values():
                    _project(module.to(dtype), hidden, position_ids[:1]).float().sum().backward()
                    _project(module, hidden, position_ids).float().sum().backward()
    finally:
        os.environ.pop(KNOB)
        for module in modules.values():
            module.to(torch.float32)
    assert [_compiled_binaries(kernel) for kernel in KERNELS] == warm, "a step compiled a binary after the warm-up"


def check_fallbacks_run_the_module(module) -> None:
    """The kernel computes no scale gradient, so a trainable scale takes the module and gets its gradient; the knob off
    takes the module too."""
    hidden, position_ids = _inputs(torch.bfloat16)
    with patch.object(head_norm._HeadNormFunction, "apply", side_effect=AssertionError("kernel ran")):
        _run(module, hidden, position_ids, "0")
        module.norm.scale.requires_grad_(True)
        try:
            _run(module, hidden, position_ids, "1")
            assert module.norm.scale.grad is not None and module.norm.scale.grad.abs().sum() > 0
        finally:
            module.norm.scale.requires_grad_(False)
            module.norm.scale.grad = None


def check_peak_is_no_higher(module) -> None:
    """One projection's forward and backward at a step's shape peaks no higher on the kernel than on the modules."""
    hidden, position_ids = _inputs(torch.bfloat16, 8192, 1)
    peaks = {}
    for knob in ("0", "1"):
        _run(module, hidden, position_ids, knob)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run(module, hidden, position_ids, knob)
        torch.cuda.synchronize()
        peaks[knob] = torch.cuda.max_memory_allocated() - base
    log(f"    peak above the inputs: upstream {peaks['0'] / 2**20:.1f} MiB, kernel {peaks['1'] / 2**20:.1f} MiB")
    assert peaks["1"] <= peaks["0"], peaks


@gpu_test_main(exact_world_size=1, prefix="head_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    modules = _modules()
    for dtype in (torch.bfloat16, torch.float32):
        for name, module in modules.items():
            module.to(dtype)
            record_check(
                checks, f"matches_upstream_{name}_{str(dtype)[6:]}", lambda: check_matches_upstream(module, dtype)
            )
            module.to(torch.float32)
        module = modules["query_full"].to(dtype)
        record_check(checks, f"layouts_{str(dtype)[6:]}", lambda: check_layouts(module, dtype))
        module.to(torch.float32)
    for name in ("query_full", "value"):
        module = modules[name].to(torch.bfloat16)
        record_check(checks, f"peak_is_no_higher_{name}", lambda: check_peak_is_no_higher(module))
        module.to(torch.float32)
    record_check(checks, "warmup_leaves_no_compile", lambda: check_the_warmup_leaves_no_compile(modules))
    for name in ("query_sliding", "relative_full"):
        module = modules[name].to(torch.bfloat16)
        record_check(checks, f"fallbacks_{name}", lambda: check_fallbacks_run_the_module(module))
        module.to(torch.float32)
    log(f"  {sum(checks.values())}/{len(checks)} checks passed")
    return {"checks": checks}


if __name__ == "__main__":
    run()
