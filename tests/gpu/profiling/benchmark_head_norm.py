#!/usr/bin/env python
"""Inkling-2-Mini's attention head norms on the upstream modules against the fused kernel, on one GPU: one attention
layer's query clip, key clip, value norm and relative-logits clip from the projected states to the contiguous
``[batch, heads, seq, width]`` tensors the attention reads, forward and backward. Prints ms per layer, CUDA kernel
launches per layer and the peak above the inputs, for a sliding and a full-attention layer.

    python tests/gpu/profiling/benchmark_head_norm.py --rows 6 --tokens 8192
"""

import argparse
import os
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from torch.profiler import ProfilerActivity, profile
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.models.families.inkling2 import _head_norm, warm_inkling2_head_norms
from tests.common.inkling2 import INKLING2_MINI_ATTENTION

KNOB = "HALO_HEAD_NORM_KERNEL"
_MIB = 2**20


def _layer(full: bool, device: str) -> torch.nn.ModuleList:
    config = Inkling2LoopTextConfig(**INKLING2_MINI_ATTENTION)
    heads, kv_heads, width = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    modules = torch.nn.ModuleList(
        [
            loop_modeling.Inkling2LoopQueryProjection(config, heads, width, log_scaling=full),
            loop_modeling.Inkling2LoopKeyValueProjection(config, kv_heads, width, 0, 0, is_key=True, dynamic=full),
            loop_modeling.Inkling2LoopKeyValueProjection(config, kv_heads, width, 0, 1, is_key=False, dynamic=full),
            loop_modeling.Inkling2LoopRelativePositionBias(config, heads, 1024, log_scaling=full),
        ]
    )
    return modules.to(device=device, dtype=torch.bfloat16).requires_grad_(False)


def _states(layer, rows: int, tokens: int, device: str):
    """The projected states each norm takes, as the layer hands them over (the key and value off their short
    convolutions, in the layout those return), as fresh leaves."""
    hidden = torch.randn(rows, tokens, INKLING2_MINI_ATTENTION["hidden_size"], device=device, dtype=torch.bfloat16)
    query, key, value, relative = layer
    with torch.no_grad():
        states = [
            query.linear(hidden).view(rows, tokens, -1, INKLING2_MINI_ATTENTION["head_dim"]),
            key.sconv(key.linear(hidden), hidden).view(rows, tokens, -1, INKLING2_MINI_ATTENTION["head_dim"]),
            value.sconv(value.linear(hidden), hidden).view(rows, tokens, -1, INKLING2_MINI_ATTENTION["head_dim"]),
            relative.linear(hidden).view(rows, tokens, relative.num_heads, -1),
        ]
    return [state.requires_grad_() for state in states]


def _block(layer, states, position_ids) -> list[torch.Tensor]:
    query, key, value, relative = layer
    return [
        # The projections' transposes, and the attention's contiguous() on them.
        _head_norm(query.norm, states[0], position_ids, heads_major=True).transpose(1, 2).contiguous(),
        _head_norm(key.norm, states[1], heads_major=True).transpose(1, 2).contiguous(),
        _head_norm(value.norm, states[2], heads_major=True).transpose(1, 2).contiguous(),
        _head_norm(relative.norm, states[3], position_ids),
    ]


def _step(layer, states, position_ids, cotangents) -> None:
    torch.autograd.backward(_block(layer, states, position_ids), cotangents)


def _measure(knob: str, layer, states, position_ids, calls: int) -> dict[str, float]:
    os.environ[KNOB] = knob
    cotangents = [torch.randn_like(out) for out in _block(layer, states, position_ids)]
    for _ in range(3):
        _step(layer, states, position_ids, cotangents)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        _step(layer, states, position_ids, cotangents)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) / calls * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _step(layer, states, position_ids, cotangents)
        torch.cuda.synchronize()
    launches = sum(1 for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA)
    for state in states:
        state.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _step(layer, states, position_ids, cotangents)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    for state in states:
        state.grad = None
    return {"ms": step_ms, "launches": launches, "peak_mib": peak / _MIB}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--calls", type=int, default=50)
    args = parser.parse_args()
    device = "cuda"
    position_ids = torch.arange(args.tokens, device=device).unsqueeze(0).expand(args.rows, -1)
    for full in (False, True):
        layer = _layer(full, device)
        warm_inkling2_head_norms(layer)
        states = _states(layer, args.rows, args.tokens, device)
        layouts = ", ".join(f"{tuple(state.stride())}" for state in states)
        print(f"{'full' if full else 'sliding'} layer, {args.rows}x{args.tokens} tokens, state strides {layouts}")
        for knob, name in (("0", "upstream"), ("1", "kernel")):
            result = _measure(knob, layer, states, position_ids, args.calls)
            print(
                f"  {name:8s} forward+backward {result['ms']:.3f} ms, {result['launches']} CUDA kernels, "
                f"peak {result['peak_mib']:.1f} MiB above the inputs"
            )


if __name__ == "__main__":
    main()
