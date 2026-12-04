#!/usr/bin/env python
"""Inkling-2-Mini's short convolutions, eager against the fused kernels, on one GPU: per convolution kind, ms per call
forward and forward plus backward, CUDA kernels launched per forward plus backward, and the peak above the inputs, with
frozen weights as under LoRA. The step line sums each kind over its calls in one Mini forward under reentrant
checkpointing (a forward, a recomputed forward and a backward per call).

    python tests/gpu/profiling/benchmark_short_convolution.py --batch 6 --tokens 8192
"""

import argparse
import os
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from torch.profiler import ProfilerActivity, profile

from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_short_convolutions

KNOB = "HALO_SHORT_CONVOLUTION_KERNEL"
HIDDEN = 2304
KV_WIDTH, KV_HEADS = 1024, 8
_MIB = 2**20
# Calls per Mini forward: 24 layers, the middle 12 run three passes, so 48 layer calls, 8 of them full-attention.
CALLS = {"post (2304)": 2 * 48, "sliding kv (1024)": 2 * 40, "dynamic kv (1024)": 2 * 8}


def _modules() -> dict[str, torch.nn.Module]:
    dynamic = loop_modeling.Inkling2LoopDynamicShortConvolution(KV_WIDTH, HIDDEN, KV_HEADS, 4, layer_idx=5, conv_idx=0)
    dynamic.weight_proj.to(torch.bfloat16)
    modules = {
        "post (2304)": loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=2),
        "sliding kv (1024)": loop_modeling.Inkling2LoopShortConvolution(KV_WIDTH, 4, layer_idx=0, conv_idx=0),
        "dynamic kv (1024)": dynamic,
    }
    for module in modules.values():
        module.cuda().requires_grad_(False)
    return modules


def _call(module, x, dynamic_input):
    if isinstance(module, loop_modeling.Inkling2LoopDynamicShortConvolution):
        return module(x, dynamic_input)
    return module(x)


def _measure(knob: str, module, x, dynamic_input, calls: int) -> dict[str, float]:
    os.environ[KNOB] = knob
    leaves = (x, dynamic_input) if isinstance(module, loop_modeling.Inkling2LoopDynamicShortConvolution) else (x,)
    cotangent = torch.randn_like(_call(module, x, dynamic_input))

    def step():
        torch.autograd.grad(_call(module, x, dynamic_input), leaves, cotangent)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(calls):
            _call(module, x, dynamic_input)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - start) / calls * 1e3
    start = time.perf_counter()
    for _ in range(calls):
        step()
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) / calls * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    launches = sum(1 for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / _MIB
    os.environ.pop(KNOB)
    return {"forward_ms": forward_ms, "step_ms": step_ms, "launches": launches, "peak_mib": peak}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--calls", type=int, default=50)
    args = parser.parse_args()
    apply_inkling2_patches()
    modules = _modules()
    warm_inkling2_short_convolutions(torch.nn.ModuleList(modules.values()))
    print(f"{torch.cuda.get_device_name()}: batch {args.batch} x {args.tokens} tokens, frozen weights, bf16 inputs")
    totals = {"0": 0.0, "1": 0.0}
    for name, module in modules.items():
        width = KV_WIDTH if "kv" in name else HIDDEN
        x = torch.randn(args.batch, args.tokens, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dynamic_input = torch.randn(
            args.batch, args.tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for knob, label in (("0", "eager"), ("1", "kernel")):
            m = _measure(knob, module, x, dynamic_input, args.calls)
            per_step = CALLS[name] * (m["forward_ms"] + m["step_ms"])
            totals[knob] += per_step
            print(
                f"  {name:18s} {label:6s}: fwd {m['forward_ms']:.3f} ms, fwd+bwd {m['step_ms']:.3f} ms, "
                f"{m['launches']} CUDA kernels per fwd+bwd, peak {m['peak_mib']:.1f} MiB above inputs; "
                f"x{CALLS[name]} calls per Mini forward: {per_step:.1f} ms"
            )
    print(f"  all convolutions of one Mini step: eager {totals['0']:.1f} ms, kernel {totals['1']:.1f} ms")


if __name__ == "__main__":
    main()
