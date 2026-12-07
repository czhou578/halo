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
    # Restored after each test, so no other test's layers keep or run in a scope.
    monkeypatch.setattr(gradient_checkpointing, "_first_pass_keeps", {})
    monkeypatch.setattr(kernel._KeepState, "enabled", False)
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
    assert kernel._KeepState.enabled is on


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
    assert replay_grads.keys() == recompute_grads.keys(), sorted(replay_grads.keys() ^ recompute_grads.keys())
    for name, grad in recompute_grads.items():
        torch.testing.assert_close(replay_grads[name], grad, rtol=1e-5, atol=1e-7, msg=name)
    # On Dynamo's eager backend a compiled call gives the relative logits, a captured view, no gradient on either path;
    # CUDA's graphs do, and tests/gpu/models/test_inkling2_attention_replay.py holds them on and off to each other.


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


def _call_inputs(requires_grad: bool) -> tuple[torch.Tensor, ...]:
    """One unpadded call's query, key, value, relative logits (transposed, as the patch emits them) and sinks."""
    generator = torch.Generator().manual_seed(0)
    batch, heads, kv_heads, length, dim, extent = 1, 4, 2, 150, 32, 16
    tensors = (
        torch.randn(batch, heads, length, dim, generator=generator),
        torch.randn(batch, kv_heads, length, dim, generator=generator),
        torch.randn(batch, kv_heads, length, dim, generator=generator),
        torch.randn(batch, length, heads, extent, generator=generator),
        torch.randn(batch, heads, length, 1, generator=generator),
    )
    return tuple(t.requires_grad_(requires_grad) for t in tensors)


def _attend(owner, tensors):
    """The layer's side of a call: its tensors computed from the leaves, as a recompute recomputes them."""
    query, key, value, bias, sinks = (t * 1 for t in tensors)
    out, _ = kernel.inkling2_relative_flex_attention(
        owner, query, key, value, None, 0.125, position_bias=bias.transpose(1, 2), sinks=sinks
    )
    return out


def test_a_kept_call_holds_none_of_its_inputs_and_its_replay_runs_no_view_backward(monkeypatch):
    """The first pass's query, key, value and relative logits go with its layer; the call keeps its output and LSE.
    The replay's gradients are the recompute's, and reading the relative logits' gradient at its edge runs no
    backward of the view rebuilt on their base."""
    _switch(monkeypatch, True)
    owner = torch.nn.Module()
    calls: list = []
    with kernel_on_cpu(calls):
        reference = _call_inputs(True)
        _attend(owner, reference).square().sum().backward()

        first = tuple(t.detach() for t in _call_inputs(False))
        scope = RecomputeScope()
        with torch.no_grad(), scope:
            query, key, value, bias, sinks = (t * 1 for t in first)
            inputs = (query, key, value, bias.transpose(1, 2))
            before = [torch._C._storage_Use_Count(t.untyped_storage()._cdata) for t in inputs]
            kernel.inkling2_relative_flex_attention(
                owner, query, key, value, None, 0.125, position_bias=inputs[3], sinks=sinks
            )
            gc.collect()
            after = [torch._C._storage_Use_Count(t.untyped_storage()._cdata) for t in inputs]
        assert after == before, "the kept graph holds an input's memory"
        kept = next(iter(scope._slots.values()))[0][kernel._KEPT]
        assert kept.out.shape == (1, 4, 150, 32)
        view_backwards: list = []
        kept.edges[3].node.register_prehook(lambda grads: view_backwards.append(1))

        replayed = _call_inputs(True)
        with scope:
            out = _attend(owner, replayed)
        out.square().sum().backward()
    assert calls == [True, True], "the reference and the first pass run the kernel; the replay runs none"
    assert not view_backwards
    for name, ref, rep in zip(
        ("query", "key", "value", "sinks"), reference[:3] + reference[4:], replayed[:3] + replayed[4:], strict=False
    ):
        torch.testing.assert_close(rep.grad, ref.grad, rtol=1e-6, atol=1e-7, msg=name)


def test_an_in_place_write_to_a_bound_input_raises(monkeypatch):
    """Saved-tensor hooks skip autograd's version check, so the kept call checks it itself."""
    _switch(monkeypatch, True)
    owner = torch.nn.Module()
    bound: list = []
    bind = kernel._DeferredInputs.bind
    monkeypatch.setattr(
        kernel._DeferredInputs, "bind", lambda self, tensors: (bound.extend(tensors), bind(self, tensors))
    )
    with kernel_on_cpu([]):
        scope = RecomputeScope()
        with torch.no_grad(), scope:
            _attend(owner, _call_inputs(False))
        with scope:
            out = _attend(owner, _call_inputs(True))
        with torch.no_grad():
            bound[0].add_(1.0)
        with pytest.raises(RuntimeError, match="modified in place"):
            out.square().sum().backward()


def test_a_second_backward_through_a_kept_graph_names_retain_graph(monkeypatch):
    _switch(monkeypatch, True)
    model = _model()
    with kernel_on_cpu([]):
        loss = model(**_batch(model, 0, 150), use_cache=False).loss
        loss.backward(retain_graph=True)
        with pytest.raises(RuntimeError, match="retain_graph=True"):
            loss.backward()


def test_a_layer_off_the_kernel_keeps_nothing_and_runs_unscoped(monkeypatch):
    """Only an ``inkling2_relative_flex`` attention layer keeps, so only its checkpoint takes a recompute scope."""
    _switch(monkeypatch, True)
    model = _model()
    model.config._attn_implementation = "eager"
    for layer in plan_layers(model):
        assert kernel._kept_bytes_per_token(layer) == 0
    model(**_batch(model, 0, 150), use_cache=False).loss.backward()
    assert not any(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in plan_layers(model))
    flex = _model()
    attention = plan_layers(flex)[0].self_attn
    assert kernel._kept_bytes_per_token(plan_layers(flex)[0]) == attention.num_heads * (attention.head_dim * 4 + 4)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
