"""``HALO_SAVE_ATTENTION_UNDER_CHECKPOINT``: under reentrant gradient checkpointing, ``inkling2_relative_flex`` keeps
each call's output and LSE from the first forward, and the recompute replays them instead of running the attention
forward again. On a tiny looped Inkling-2-Mini: the same losses and gradients as the recompute over several micro-steps,
one kernel call per layer call, nothing kept after the backward, no input held by a kept call, no compile after the
warm-up, and the old path with the switch off or a non-reentrant checkpoint."""

from __future__ import annotations

import contextlib
import gc
import weakref
from unittest import mock

import pytest
import torch
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import flex_attention

from halo.models import gradient_checkpointing
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    SAVE_ATTENTION_UNDER_CHECKPOINT_ENV,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import RecomputeScope
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import layer_passes
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

MICRO_STEPS = 3
# The tiny config's window and relative extent are 16: 48 tokens pad to one tile and a row; 150 run unpadded.
LENGTHS = (48, 150)


@pytest.fixture(autouse=True)
def patched_family(monkeypatch):
    # Restored after each test, so no other test's checkpoints run in a scope.
    monkeypatch.setattr(gradient_checkpointing, "_scope_every_checkpoint", False)
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _switch(monkeypatch, on: bool) -> None:
    if on:
        monkeypatch.setenv(SAVE_ATTENTION_UNDER_CHECKPOINT_ENV, "1")
    else:
        monkeypatch.delenv(SAVE_ATTENTION_UNDER_CHECKPOINT_ENV, raising=False)
    register_inkling2_relative_flex()


@contextlib.contextmanager
def kernel_on_cpu(calls: list):
    """The kernel on Dynamo's eager backend, with FlexAttention's refusal of a CPU backward lifted. ``calls`` receives
    each compiled call's grad mode."""
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def traced(query, key, value, **kwargs):
        calls.append(torch.is_grad_enabled())
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _model(dtype: torch.dtype = torch.float32, *, reentrant: bool = True, frozen_qkv: bool = False):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model = model.to(dtype).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if frozen_qkv:
        # The recompute's query, key and value then take no gradient, the relative logits and o_proj do.
        for name, param in model.named_parameters():
            if any(f"self_attn.{proj}." in name for proj in ("q_proj", "k_proj", "v_proj")):
                param.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    return model


def _layer_calls(model) -> int:
    return sum(layer_passes(model.config))


def _batch(model, step: int, length: int) -> dict:
    generator = torch.Generator().manual_seed(100 + step)
    ids = torch.randint(3, model.config.vocab_size, (2, length), generator=generator)
    mask = torch.ones_like(ids)
    mask[1, : 5 + step] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-6)).item()


def _train(model, length: int) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], list[list[bool]]]:
    """``MICRO_STEPS`` forwards and backwards, gradients accumulated; the losses, gradients and each step's calls."""
    losses, calls_per_step = [], []
    model.zero_grad(set_to_none=True)
    for step in range(MICRO_STEPS):
        calls: list = []
        with kernel_on_cpu(calls):
            loss = model(**_batch(model, step, length), use_cache=False).loss
            loss.backward()
        losses.append(loss.detach())
        calls_per_step.append(calls)
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return losses, grads, calls_per_step


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("frozen_qkv", [False, True], ids=["all train", "q k v frozen"])
def test_the_replay_matches_the_recompute(monkeypatch, length, frozen_qkv):
    _switch(monkeypatch, False)
    recompute_losses, recompute_grads, recompute_calls = _train(_model(frozen_qkv=frozen_qkv), length)
    eager = _model(frozen_qkv=frozen_qkv)
    eager.config._attn_implementation = "eager"
    eager_losses, eager_grads, _ = _train(eager, length)
    _switch(monkeypatch, True)
    model = _model(frozen_qkv=frozen_qkv)
    replay_losses, replay_grads, replay_calls = _train(model, length)

    layer_calls = _layer_calls(model)
    assert all(calls == [False] * layer_calls + [True] * layer_calls for calls in recompute_calls), (
        "premise: without the switch the recompute runs the attention forward again"
    )
    assert all(calls == [True] * layer_calls for calls in replay_calls), (
        "the first pass runs the training graph once a layer call, and the recompute runs no attention forward"
    )
    for recompute, replay in zip(recompute_losses, replay_losses, strict=True):
        torch.testing.assert_close(replay, recompute, rtol=1e-6, atol=0)
    # On Dynamo's eager backend the recompute's graph gives the relative logits, a captured view, no gradient (CUDA's
    # does), so those gradients are held to the eager attention's.
    assert recompute_grads.keys() <= replay_grads.keys()
    for name, grad in recompute_grads.items():
        torch.testing.assert_close(replay_grads[name], grad, rtol=1e-5, atol=1e-7, msg=name)
    assert replay_grads.keys() == eager_grads.keys(), sorted(replay_grads.keys() ^ eager_grads.keys())
    for name, grad in eager_grads.items():
        assert _gap(replay_grads[name], grad) < 2e-4, f"{name}: {_gap(replay_grads[name], grad):.2e}"
    for replay, eager_loss in zip(replay_losses, eager_losses, strict=True):
        assert _gap(replay, eager_loss) < 2e-4
    assert any("self_attn.relative_position_bias" in name for name in replay_grads), "premise: the bias trains"


def _kept_outputs(monkeypatch) -> list[weakref.ref]:
    """A weak reference to each kept call's output, as the first pass keeps it."""
    refs: list[weakref.ref] = []
    keep = kernel._first_pass_kept_for_replay

    def recording(slot, *args, **kwargs):
        result = keep(slot, *args, **kwargs)
        refs.append(weakref.ref(slot[kernel._KEPT].out))
        return result

    monkeypatch.setattr(kernel, "_first_pass_kept_for_replay", recording)
    return refs


def test_every_kept_tensor_is_freed_by_its_backward(monkeypatch):
    _switch(monkeypatch, True)
    model = _model()
    refs = _kept_outputs(monkeypatch)
    calls: list = []
    with kernel_on_cpu(calls):
        for step in range(MICRO_STEPS):
            refs.clear()
            loss = model(**_batch(model, step, 150), use_cache=False).loss
            gc.collect()
            assert len(refs) == _layer_calls(model)
            assert all(ref() is not None for ref in refs), "the first pass keeps every call's output to the backward"
            loss.backward()
            del loss
            gc.collect()
            assert all(ref() is None for ref in refs), "a kept output outlived its backward"


def test_a_kept_call_holds_none_of_its_inputs(monkeypatch):
    """The first pass's query, key, value and relative logits go with its layer; the call keeps its output and LSE."""
    _switch(monkeypatch, True)
    torch.manual_seed(0)
    batch, heads, kv_heads, length, dim, extent = 1, 4, 2, 150, 32, 16
    query = torch.randn(batch, heads, length, dim)
    key, value = (torch.randn(batch, kv_heads, length, dim) for _ in range(2))
    position_bias = torch.randn(batch, length, heads, extent).transpose(1, 2)
    sinks = torch.randn(batch, heads, length, 1)
    inputs = (query, key, value, position_bias)
    before = [torch._C._storage_Use_Count(t.untyped_storage()._cdata) for t in inputs]
    scope = RecomputeScope()
    owner = torch.nn.Module()
    calls: list = []
    with kernel_on_cpu(calls), torch.no_grad(), scope:
        kernel.inkling2_relative_flex_attention(
            owner, *inputs[:3], None, 0.125, position_bias=position_bias, sinks=sinks
        )
    gc.collect()
    kept = next(iter(scope._slots.values()))[0][kernel._KEPT]
    assert kept.out.shape == (batch, heads, length, dim)
    after = [torch._C._storage_Use_Count(t.untyped_storage()._cdata) for t in inputs]
    assert after == before, "the kept graph holds an input's memory"


def test_switch_off_runs_the_old_path(monkeypatch):
    _switch(monkeypatch, False)
    monkeypatch.setattr(kernel, "_first_pass_kept_for_replay", mock.Mock(side_effect=AssertionError("kept a call")))
    model = _model()
    _losses, _grads, calls_per_step = _train(model, 150)
    layer_calls = _layer_calls(model)
    assert all(calls == [False] * layer_calls + [True] * layer_calls for calls in calls_per_step)
    assert not any(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in plan_layers(model)), (
        "the switch off scopes no checkpoint"
    )


def test_a_non_reentrant_checkpoint_keeps_nothing(monkeypatch):
    """Its first pass records the graph, so the recompute runs the attention forward as before."""
    _switch(monkeypatch, True)
    monkeypatch.setattr(kernel, "_first_pass_kept_for_replay", mock.Mock(side_effect=AssertionError("kept a call")))
    model = _model(reentrant=False)
    _losses, grads, calls_per_step = _train(model, 150)
    layer_calls = _layer_calls(model)
    assert all(calls == [True] * (2 * layer_calls) for calls in calls_per_step)
    assert grads


def test_an_unscoped_or_no_grad_forward_keeps_nothing(monkeypatch):
    _switch(monkeypatch, True)
    monkeypatch.setattr(kernel, "_first_pass_kept_for_replay", mock.Mock(side_effect=AssertionError("kept a call")))
    model = _model()
    calls: list = []
    with kernel_on_cpu(calls), torch.no_grad():
        model(**_batch(model, 0, 150), use_cache=False)
    model.eval()
    with kernel_on_cpu(calls), torch.no_grad():
        model(**_batch(model, 0, 150), use_cache=False)
    assert calls == [False] * (2 * _layer_calls(model))


@pytest.mark.usefixtures("fresh_dynamo")
def test_a_warmed_model_compiles_nothing_with_the_switch_on(monkeypatch):
    _switch(monkeypatch, True)
    model = _model(torch.bfloat16)
    calls: list = []
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for step in range(MICRO_STEPS):
                for length in LENGTHS:
                    calls.clear()
                    model(**_batch(model, step, length), use_cache=False).loss.backward()
                    assert calls == [True] * _layer_calls(model)
