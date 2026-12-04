#!/usr/bin/env python
"""Inkling-2-Mini's attention residuals on the matmuls against the fused kernel, on one GPU: ms per call forward and
forward plus backward, the memory one call's graph holds from its forward to its backward, and its peak above the
inputs. The message residual reads the previous pass's blocks as a slice; the block residual's partial block is fp32,
as at an MLP input.

    python tests/gpu/profiling/benchmark_attention_residual.py --rows 6 --tokens 8192 --blocks 5
"""

import argparse
import os
import time
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
    warm_inkling2_attention_residuals,
)

KNOB = "HALO_ATTENTION_RESIDUAL_KERNEL"
HIDDEN = 2304
_GIB = 2**30


def _forward(module, block_states, partial) -> torch.Tensor:
    if isinstance(module, loop_modeling.Inkling2LoopMessageAttentionResidual):
        return _message_attention_residual_forward(module, block_states, partial, 0)
    return torch.stack(_block_attention_residual_forward(module, block_states, partial))


def _measure(knob: str, module, block_states, partial, leaves, calls: int) -> dict[str, float]:
    os.environ[KNOB] = knob
    cotangent = torch.randn_like(_forward(module, block_states, partial))
    for _ in range(3):
        torch.autograd.grad(_forward(module, block_states, partial), leaves, cotangent)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        _forward(module, block_states, partial)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - start) / calls * 1e3
    start = time.perf_counter()
    for _ in range(calls):
        torch.autograd.grad(_forward(module, block_states, partial), leaves, cotangent)
    torch.cuda.synchronize()
    step_ms = (time.perf_counter() - start) / calls * 1e3
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = _forward(module, block_states, partial)
    torch.cuda.synchronize()
    graph = torch.cuda.memory_allocated() - base
    torch.autograd.grad(out, leaves, cotangent)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return {"forward_ms": forward_ms, "fwd_bwd_ms": step_ms, "graph_gib": graph / _GIB, "peak_gib": peak / _GIB}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--calls", type=int, default=20)
    args = parser.parse_args()
    apply_inkling2_patches()
    config = SimpleNamespace(
        hidden_size=HIDDEN, _attn_implementation="eager", loop_layer_index_start=6, loop_layer_index_end=18
    )
    block = loop_modeling.Inkling2LoopBlockAttentionResidual(config).cuda()
    message = loop_modeling.Inkling2LoopMessageAttentionResidual(config).cuda()
    for module in (block, message):
        torch.nn.init.normal_(module.query, std=2.0)
        module.query.requires_grad_(False)
    start = time.perf_counter()
    warm_inkling2_attention_residuals(torch.nn.ModuleList([block, message]))
    print(f"warm-up: {time.perf_counter() - start:.1f} s")
    shape = (args.rows, args.tokens)
    # The message residual: the previous pass's blocks past two leading ones, bf16, and a bf16 partial block.
    message_leaf = torch.randn(*shape, args.blocks + 2, HIDDEN, device="cuda", dtype=torch.bfloat16)
    message_leaf.requires_grad_()
    message_partial = torch.randn(*shape, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # The block residual at an MLP input: bf16 finished blocks and an fp32 partial block.
    block_leaf = torch.randn(*shape, args.blocks, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    block_partial = torch.randn(*shape, HIDDEN, device="cuda", requires_grad=True)
    cases = (
        ("message, 4 queries", message, message_leaf[..., 2:, :], message_partial, (message_leaf, message_partial)),
        ("block, 1 query", block, block_leaf, block_partial, (block_leaf, block_partial)),
    )
    print(f"{args.rows} x {args.tokens} tokens, {args.blocks} finished blocks + the partial one, hidden {HIDDEN}")
    for name, module, states, partial, leaves in cases:
        for label, knob in (("matmuls", "0"), ("kernel", "1")):
            result = _measure(knob, module, states, partial, leaves, args.calls)
            print(
                f"  {name:18s} {label:8s} forward {result['forward_ms']:7.2f} ms  fwd+bwd {result['fwd_bwd_ms']:7.2f} ms"
                f"  graph {result['graph_gib']:6.2f} GiB  peak {result['peak_gib']:6.2f} GiB"
            )


if __name__ == "__main__":
    main()
