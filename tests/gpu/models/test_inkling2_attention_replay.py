#!/usr/bin/env python
"""``HALO_SAVE_ATTENTION_UNDER_CHECKPOINT`` at Inkling-2-Mini's attention shape (24 query and 8 KV heads of 128,
relative extent 1024), two rows of 8,192 tokens, on a sliding (window 1024) and a full layer, each run as one looped
layer's three passes under the reentrant checkpoint Halo scopes, with the query, key and value token-major views and
heads-major tensors: with the keep on, the output and every gradient are bit-identical to the keep off, the recompute
runs no attention forward, what the forward holds to the backward grows by the kept outputs and LSEs alone (no query,
key, value or relative logits), and no call compiles after the first step."""

import functools
import time
from unittest import mock

import torch
import torch.utils.checkpoint

from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
BATCH, LENGTH, HIDDEN = 2, 8192, 2304
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
PASSES = 3
WINDOWS = {"sliding": 1024, "full": None}


def _weights() -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(0)

    def weight(*shape, std=0.02):
        w = torch.randn(shape, device=DEV, generator=generator) * std
        return w.to(torch.bfloat16).requires_grad_()

    return {
        "q": weight(HIDDEN, HEADS * HEAD_DIM),
        "k": weight(HIDDEN, KV_HEADS * HEAD_DIM),
        "v": weight(HIDDEN, KV_HEADS * HEAD_DIM),
        "bias": weight(HIDDEN, HEADS * EXTENT),
        "sinks": weight(HIDDEN, HEADS),
        "o": weight(HEADS * HEAD_DIM, HIDDEN, std=0.01),
    }


def _attention_layer(hidden, module, weights, window, heads_major):
    """One attention call with the relative logits as the transposed ``[batch, q_len, heads, rel_extent]`` the patch
    emits, and the query, key and value as transposed token-major views or, as the real layers hand them over,
    heads-major ``[batch, heads, q_len, head_dim]`` tensors the kernel takes without a copy."""
    batch, length, _ = hidden.shape

    def heads(t, count):
        t = t.view(batch, length, count, HEAD_DIM).transpose(1, 2)
        return t.contiguous() if heads_major else t

    query = heads(hidden @ weights["q"], HEADS)
    key = heads(hidden @ weights["k"], KV_HEADS)
    value = heads(hidden @ weights["v"], KV_HEADS)
    bias = (hidden @ weights["bias"]).view(batch, length, HEADS, EXTENT).transpose(1, 2)
    sinks = (hidden @ weights["sinks"]).view(batch, length, HEADS, 1).transpose(1, 2)
    position_ids = torch.arange(length, device=hidden.device).unsqueeze(0)
    out, _ = inkling2_relative_flex_attention(
        module,
        query,
        key,
        value,
        None,
        HEAD_DIM**-0.5,
        sliding_window=window,
        position_bias=bias,
        sinks=sinks,
        position_ids=position_ids,
    )
    return out.flatten(-2) @ weights["o"]


def _step(save: bool, window, heads_major, weights, hidden) -> tuple[dict[str, torch.Tensor], int, float]:
    """The looped layer's passes forward and backward: the output and gradients, the bytes the forward holds to the
    backward, and the step's milliseconds."""
    kernel._set_keeps_attention(save)
    checkpoint = scoped_checkpoint_func(functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=True))
    module = torch.nn.Module()
    for w in weights.values():
        w.grad = None
    x = hidden.detach().requires_grad_()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    h = x
    for _ in range(PASSES):
        h = h + checkpoint(_attention_layer, h, module, weights, window, heads_major)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    h.float().square().mean().backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1e3
    result = {"output": h.detach(), "x": x.grad} | {name: w.grad.clone() for name, w in weights.items()}
    return result, held, ms


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()


def check_replay_matches_recompute(window_name: str, heads_major: bool) -> None:
    window = WINDOWS[window_name]
    weights = _weights()
    hidden = torch.randn(BATCH, LENGTH, HIDDEN, device=DEV, generator=torch.Generator(device=DEV).manual_seed(1))
    hidden = hidden.to(torch.bfloat16)
    calls: list = []
    compiled = kernel._compiled_flex

    def counting(*args, **kwargs):
        calls.append(torch.is_grad_enabled())
        return compiled(*args, **kwargs)

    with mock.patch.object(kernel, "_compiled_flex", counting):
        for save in (False, True):  # the first step of each compiles what it needs
            _step(save, window, heads_major, weights, hidden)
        calls.clear()
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            off, off_held, off_ms = _step(False, window, heads_major, weights, hidden)
            off_calls, calls[:] = list(calls), []
            on, on_held, on_ms = _step(True, window, heads_major, weights, hidden)
            on_calls = list(calls)
    kernel._set_keeps_attention(False)

    assert off_calls == [False] * PASSES + [True] * PASSES, f"premise: off runs each pass twice, got {off_calls}"
    assert on_calls == [True] * PASSES, f"on runs each pass's attention once, got {on_calls}"
    gaps = {name: _gap(on[name], off[name]) for name in off}
    worst = max(gaps, key=gaps.get)
    kept = PASSES * (BATCH * HEADS * LENGTH * (HEAD_DIM * 2 + 4))
    extra = on_held - off_held
    log(
        f"  {window_name}, {'heads' if heads_major else 'token'}-major: worst gap {gaps[worst]:.2e} ({worst}); forward holds {off_held / 2**20:.0f} MiB off, "
        f"{on_held / 2**20:.0f} MiB on (+{extra / 2**20:.0f}, kept output and LSE {kept / 2**20:.0f} MiB); step "
        f"{off_ms:.1f} ms off, {on_ms:.1f} ms on"
    )
    differing = [name for name in off if not torch.equal(on[name], off[name])]
    assert not differing, f"on is not bit-identical to off: {differing}, gaps {gaps}"
    assert extra <= 1.25 * kept + 64 * 2**20, f"the forward holds {extra} bytes more, the kept tensors are {kept}"
    assert "aliased" not in kernel._KeepState.logged, "a call's graph saved a view of an input, so nothing was kept"


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention_replay", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    for name in WINDOWS:
        for layout, heads_major in (("token_major", False), ("heads_major", True)):
            record_check(
                checks,
                f"replay_matches_recompute_{name}_{layout}",
                functools.partial(check_replay_matches_recompute, name, heads_major),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
