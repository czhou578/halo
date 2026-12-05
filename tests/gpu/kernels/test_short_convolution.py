#!/usr/bin/env python
"""Inkling 2's fused short-convolution kernels against the eager convolutions they replace, at Inkling-2-Mini's widths
through the patched module forwards: the post-sublayer and sliding K/V static convolutions and the full layers'
dynamic K/V, on plain, padded and packed rows, bf16 inputs, outputs and every gradient (input, per-token weights,
trainable weights), each held to an fp64 reference. A load-time warm-up leaves no step a kernel to compile, the knob
off runs the eager path, and the kernel's peak memory stays at or below the eager path's."""

import os
from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import short_convolution
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_short_convolutions
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.short_convolution_reference import (
    KERNELS,
    Case,
    packed_positions,
    padding_mask,
    reference_dynamic_short_convolution,
    reference_short_convolution,
    run_kernel,
)

DEV = "cuda"
HIDDEN = 2304  # Inkling-2-Mini
KV_HEADS, HEAD_DIM = 8, 128
KNOB = "HALO_SHORT_CONVOLUTION_KERNEL"
# Rows of an odd length, so the last tile is partial; a packed row with documents shorter than the taps.
CASES = (
    Case("plain", 2, 1031, False, None, False),
    Case("padded", 2, 1031, True, None, False),
    Case("packed", 1, 4100, False, (1, 3, 1000, 3096), False),
    Case("trainable", 2, 1031, True, None, True),
    Case("packed_trainable", 1, 4100, False, (2, 4098), True),
)
FUNCTIONS = (short_convolution._ShortConvolution, short_convolution._DynamicShortConvolution)


def _modules() -> dict[str, torch.nn.Module]:
    generator = torch.Generator(device=DEV).manual_seed(0)
    modules = {
        "post": loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=2),
        "kv": loop_modeling.Inkling2LoopShortConvolution(KV_HEADS * HEAD_DIM, 4, layer_idx=0, conv_idx=0),
        "dynamic": loop_modeling.Inkling2LoopDynamicShortConvolution(
            KV_HEADS * HEAD_DIM, HIDDEN, KV_HEADS, 4, layer_idx=5, conv_idx=0
        ),
    }
    with torch.no_grad():
        for name, module in modules.items():
            module.to(DEV)
            if name == "dynamic":
                # The release initializes the static taps at zero; trained taps are not.
                module.static_weight.normal_(std=0.3, generator=generator)
                module.weight_proj.weight.normal_(std=HIDDEN**-0.5, generator=generator)
                module.weight_proj.to(torch.bfloat16).requires_grad_(False)
            else:
                module.conv1d.weight.normal_(std=0.3, generator=generator)
    return modules


def _is_dynamic(module) -> bool:
    return isinstance(module, loop_modeling.Inkling2LoopDynamicShortConvolution)


def _weight(module) -> torch.nn.Parameter:
    return module.static_weight if _is_dynamic(module) else module.conv1d.weight


def _inputs(module, case: Case, seed: int = 1):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    channels = module.static_weight.shape[-1] if _is_dynamic(module) else module.conv1d.in_channels
    x = (torch.randn(case.batch, case.seq_len, channels, device=DEV, generator=generator) * 2).to(torch.bfloat16)
    dynamic_input = torch.randn(case.batch, case.seq_len, HIDDEN, device=DEV, generator=generator).to(torch.bfloat16)
    mask = padding_mask(case.batch, case.seq_len, DEV) if case.padded else None
    positions = None if case.documents is None else packed_positions(case.documents, DEV)
    return x.requires_grad_(), dynamic_input.requires_grad_(), mask, positions


def _probe(shape) -> torch.Tensor:
    return torch.randn(shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(2))


def _gradients(module, out, x, dynamic_input) -> dict[str, torch.Tensor]:
    leaves = {"input grad": x}
    if _is_dynamic(module):
        leaves["dynamic input grad"] = dynamic_input
    if _weight(module).requires_grad:
        leaves["weight grad"] = _weight(module)
    grads = torch.autograd.grad((out.float() * _probe(out.shape)).sum(), list(leaves.values()))
    return {"output": out.detach(), **dict(zip(leaves, grads, strict=True))}


def _run(module, x, dynamic_input, mask, positions, knob: str) -> dict[str, torch.Tensor]:
    """The patched forward's output and gradients, the knob at ``knob``, ``positions`` set as the decoder layer sets
    them."""
    os.environ[KNOB] = knob
    module.document_positions = positions
    try:
        args = (x, dynamic_input) if _is_dynamic(module) else (x,)
        return _gradients(module, module(*args, conv_mask=mask), x, dynamic_input)
    finally:
        module.document_positions = None
        os.environ.pop(KNOB)


def _reference(module, x, dynamic_input, mask, positions) -> dict[str, torch.Tensor]:
    float_mask = None if mask is None else mask.float()
    if _is_dynamic(module):
        out = reference_dynamic_short_convolution(
            x, module.weight_proj(dynamic_input), module.static_weight, module.num_heads, float_mask, positions
        )
    else:
        out = reference_short_convolution(x, module.conv1d.weight.squeeze(1), float_mask, positions)
    return _gradients(module, out, x, dynamic_input)


def check_matches_eager(module, case: Case) -> None:
    """The kernel's output and gradients sit as close to an fp64 reference as the eager path's: both compute in fp32
    in different orders and round to the input's dtype, so neither matches the other bit for bit."""
    _weight(module).requires_grad_(case.trainable_weights)
    inputs = _inputs(module, case)
    applies = [patch.object(function, "apply", wraps=function.apply) for function in FUNCTIONS]
    with applies[0] as static_apply, applies[1] as dynamic_apply:
        kernel = _run(module, *inputs, "1")
        assert static_apply.call_count + dynamic_apply.call_count == 1, "the kernel did not run with the knob on"
        eager = _run(module, *inputs, "0")
        assert static_apply.call_count + dynamic_apply.call_count == 1, "the kernel ran with the knob off"
    reference = _reference(module, *inputs)
    assert kernel.keys() == eager.keys() == reference.keys()
    for name, exact in reference.items():
        got, want = kernel[name], eager[name]
        assert got.dtype == want.dtype and got.shape == want.shape, name
        kernel_error = (got.double() - exact.double()).abs().max().item()
        eager_error = (want.double() - exact.double()).abs().max().item()
        floor = 1e-6 * exact.abs().max().item()
        log(f"    {name}: kernel {kernel_error:.2e}, eager {eager_error:.2e} off fp64")
        assert kernel_error <= 2 * eager_error + floor, f"{name}: kernel {kernel_error:.3g}, eager {eager_error:.3g}"
    _weight(module).requires_grad_(True)


def _kernel_output_and_input_grad(module, x, dynamic, positions, cotangent) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().requires_grad_()
    if _is_dynamic(module):
        weight = module.static_weight.detach()
        out = run_kernel(x, weight, dynamic, module.num_heads, None, positions)
    else:
        out = run_kernel(x, module.conv1d.weight.detach().squeeze(1), None, None, None, positions)
    (grad,) = torch.autograd.grad((out.float() * cotangent).sum(), x)
    return out.detach(), grad


def check_documents_stay_apart(module) -> None:
    """On a packed row, each document's output and input gradient are bit for bit that document's run alone: every
    tap that would cross a document start adds an exact zero, as a row start's does."""
    documents = (5, 700, 323)
    seq_len = sum(documents)
    x, _, _, positions = _inputs(module, Case("packed", 1, seq_len, False, documents, False))
    generator = torch.Generator(device=DEV).manual_seed(3)
    dynamic = (
        torch.randn(1, seq_len, module.num_heads * 4, device=DEV, generator=generator).to(torch.bfloat16)
        if _is_dynamic(module)
        else None
    )
    cotangent = _probe(x.shape)
    packed = _kernel_output_and_input_grad(module, x, dynamic, positions, cotangent)
    start = 0
    for length in documents:
        piece = slice(start, start + length)
        alone = _kernel_output_and_input_grad(
            module, x[:, piece], None if dynamic is None else dynamic[:, piece], None, cotangent[:, piece]
        )
        assert torch.equal(packed[0][:, piece], alone[0]), f"document at {start}: outputs differ"
        assert torch.equal(packed[1][:, piece], alone[1]), f"document at {start}: input gradients differ"
        start += length


def _compiled_binaries() -> list[int]:
    return [sum(len(cache[0]) for cache in kernel.device_caches.values()) for kernel in KERNELS]


def check_the_warmup_leaves_no_compile(modules) -> None:
    """After the load-time warm-up, no row count, padding, packing, weight gradient or input dtype a step brings
    compiles a binary."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    warm_inkling2_short_convolutions(torch.nn.ModuleList(modules.values()))
    warm = _compiled_binaries()
    assert all(warm), f"the warm-up compiled nothing for a kernel: {warm}"
    os.environ[KNOB] = "1"
    try:
        for case in (
            Case("one", 1, 1, False, None, False),
            Case("odd", 3, 17, True, None, True),
            Case("packed", 1, 1031, False, (1, 1030), False),
        ):
            for dtype in (torch.bfloat16, torch.float32):
                for module in modules.values():
                    _weight(module).requires_grad_(case.trainable_weights)
                    x, dynamic_input, mask, positions = _inputs(module, case)
                    x = x.detach().to(dtype).requires_grad_()
                    dynamic_input = dynamic_input.detach().to(dtype).requires_grad_()
                    if _is_dynamic(module):
                        module.weight_proj.to(dtype)
                    module.document_positions = positions
                    try:
                        args = (x, dynamic_input) if _is_dynamic(module) else (x,)
                        module(*args, conv_mask=mask).float().sum().backward()
                    finally:
                        module.document_positions = None
                        if _is_dynamic(module):
                            module.weight_proj.to(torch.bfloat16)
                    _weight(module).requires_grad_(True)
    finally:
        os.environ.pop(KNOB)
    assert _compiled_binaries() == warm, "a step compiled a binary after the warm-up"


def check_peak_memory_at_or_below_eager(module) -> None:
    """One call's forward and backward, frozen weights as under LoRA: the kernel's peak above its inputs is at most
    the eager path's."""
    _weight(module).requires_grad_(False)
    case = Case("plain", 2, 4096, False, None, False)
    x, dynamic_input, mask, positions = _inputs(module, case)
    peaks = {}
    for knob in ("0", "1"):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run(module, x, dynamic_input, mask, positions, knob)
        torch.cuda.synchronize()
        peaks[knob] = (torch.cuda.max_memory_allocated() - base) / 2**20
    log(f"    peak above inputs: eager {peaks['0']:.1f} MiB, kernel {peaks['1']:.1f} MiB")
    assert peaks["1"] <= peaks["0"], peaks
    _weight(module).requires_grad_(True)


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    modules = _modules()
    for name, module in modules.items():
        for case in CASES:
            record_check(checks, f"matches_eager_{name}_{case.name}", lambda: check_matches_eager(module, case))
        record_check(checks, f"documents_stay_apart_{name}", lambda: check_documents_stay_apart(module))
        record_check(checks, f"peak_memory_{name}", lambda: check_peak_memory_at_or_below_eager(module))
    record_check(checks, "warmup_leaves_no_compile", lambda: check_the_warmup_leaves_no_compile(modules))
    log(f"  {sum(checks.values())}/{len(checks)} checks passed")
    return {"checks": checks}


if __name__ == "__main__":
    run()
