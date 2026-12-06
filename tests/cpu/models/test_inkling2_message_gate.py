#!/usr/bin/env python
"""Inkling-2-Mini's message gates: a looped layer's q, k and v gates take one norm of their shared hidden state, and
each gate's forget and message projections run as one matmul where nothing wraps them. Both are the same math as one
norm and two projections per gate; ``test_inkling2_loop_stock_parity.py`` checks the whole model against stock."""

from __future__ import annotations

import collections

import pytest
import torch

import halo.models.families.inkling2 as inkling2
from halo.models.families.inkling2 import (
    _EXPECTED_MESSAGE_GATE_FALLBACK,
    _gate_activations,
    _message_gate_fallback,
    _message_gate_forward,
    apply_inkling2_patches,
    message_gate_layouts,
)
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LENGTH = 24


@pytest.fixture
def model():
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    return model.train()


def _gates(model):
    return {name: module for name, module in model.named_modules() if name.endswith("_message_gate")}


def test_the_k_and_v_gates_reuse_the_q_gates_hidden_norm(model):
    gates = _gates(model)
    assert gates, "premise: the tiny model has looped layers"
    norm_calls, gate_calls = collections.Counter(), collections.Counter()
    for name, gate in gates.items():
        gate.register_forward_pre_hook(lambda module, args, name=name: gate_calls.update([name]))
        gate.norm.register_forward_pre_hook(lambda module, args, name=name: norm_calls.update([name]))
    vocab = model.config.get_text_config().vocab_size
    input_ids = torch.randint(3, vocab, (2, LENGTH), generator=torch.Generator().manual_seed(1))
    model(input_ids=input_ids, use_cache=False).logits.square().mean().backward()

    assert gate_calls
    modules = dict(model.named_modules())
    shared = 0
    for name, calls in gate_calls.items():
        # A sliding looped layer hands its q, k and v gates one hidden state: the q and MLP gates norm hidden state
        # and message, k and v only their message. A full looped layer's q, k and v inputs differ, so each norms both.
        layer = type(modules[name.rpartition(".")[0]]).__name__
        reuses = layer.endswith("SlidingLoopDecoderLayer") and name.endswith(("k_message_gate", "v_message_gate"))
        shared += reuses
        assert norm_calls[name] == (1 if reuses else 2) * calls, name
    assert shared, "premise: the tiny model has a sliding looped layer"


def test_the_shared_norm_and_fused_projection_match_the_upstream_gate(model):
    gate = next(iter(_gates(model).values()))
    hidden_states, message = torch.randn(2, 5, model.config.get_text_config().hidden_size).unbind(0)
    hidden_states, message = hidden_states[None], message[None]

    def upstream(hidden_states, message):
        hidden_states, message = hidden_states.float(), message.float()
        gate_hidden = torch.cat([gate.norm(hidden_states), gate.norm(message)], dim=-1)
        gate_hidden = gate.down_proj(gate_hidden)
        forget = torch.tanh(gate.forget_gate_proj(gate_hidden))
        gain = torch.tanh(gate.message_gate_proj(gate_hidden))
        return (1 - forget) * hidden_states + gain * message

    expected = upstream(hidden_states, message)
    torch.testing.assert_close(_message_gate_forward(gate, hidden_states, message), expected, rtol=1e-6, atol=1e-6)
    # Three gates of one layer call sharing the norm give the same results as three unshared calls.
    shared = {"left": 3}
    gate._inkling2_shared_hidden_norm = shared
    try:
        for _ in range(3):
            torch.testing.assert_close(
                _message_gate_forward(gate, hidden_states, message), expected, rtol=1e-6, atol=1e-6
            )
        assert "normed" not in shared, "the last reader drops the shared norm"
    finally:
        gate._inkling2_shared_hidden_norm = None


def test_a_wrapped_projection_runs_through_its_own_call(model):
    gate = next(iter(_gates(model).values()))
    gate_hidden = torch.randn(3, gate.forget_gate_proj.in_features)
    fused = _gate_activations(gate, gate_hidden)
    calls = []
    handle = gate.forget_gate_proj.register_forward_hook(lambda *args: calls.append(1))
    try:
        separate = _gate_activations(gate, gate_hidden)
    finally:
        handle.remove()
    assert calls == [1], "a hooked projection keeps its own call"
    for a, b in zip(fused, separate, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


class _OnCuda:
    """A CPU tensor's shape and dtype presented as a CUDA tensor, for the fallback's checks alone."""

    def __init__(self, tensor: torch.Tensor):
        self.shape, self.dtype, self.is_cuda = tensor.shape, tensor.dtype, True
        self.numel = tensor.numel


def test_the_knob_and_cpu_take_the_eager_gate_and_only_an_unexpected_reason_logs(model, monkeypatch, caplog):
    gate = next(iter(_gates(model).values()))
    hidden_states = torch.randn(1, 3, model.config.get_text_config().hidden_size)
    on_cuda = _OnCuda(hidden_states)
    monkeypatch.delenv("HALO_MESSAGE_GATE_KERNEL", raising=False)
    assert _message_gate_fallback(gate, on_cuda, on_cuda) is None, "premise: the kernels run on CUDA with the knob on"
    assert _message_gate_fallback(gate, hidden_states, hidden_states) == _EXPECTED_MESSAGE_GATE_FALLBACK
    half = _OnCuda(hidden_states.half())
    assert "torch.float16" in _message_gate_fallback(gate, half, half)
    monkeypatch.setenv("HALO_MESSAGE_GATE_KERNEL", "0")
    assert _message_gate_fallback(gate, on_cuda, on_cuda) == _EXPECTED_MESSAGE_GATE_FALLBACK

    monkeypatch.setattr(inkling2, "_warned_message_gate_fallbacks", set())
    with caplog.at_level("WARNING", logger=inkling2.logger.name):
        _message_gate_forward(gate, hidden_states, hidden_states)
        assert not caplog.records, "the knob off or a CPU run logged a fallback"
        monkeypatch.setattr(inkling2, "_message_gate_fallback", lambda *args: "a test reason")
        for _ in range(2):
            _message_gate_forward(gate, hidden_states, hidden_states)
    assert [r.getMessage() for r in caplog.records] == ["Inkling-2-Mini's message gates run eagerly on a test reason."]


def test_the_layouts_name_each_gate_width_and_eps(model):
    config = model.config.get_text_config()
    assert message_gate_layouts(model) == {(config.hidden_size, config.rms_norm_eps)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
