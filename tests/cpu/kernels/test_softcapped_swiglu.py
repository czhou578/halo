#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU as a fused GLU combine. The resolver latches it only for a module that computes it
bit for bit, the combine hands the kernel its own caps, and the kernel body's gradient matches the eager one. The
Triton body runs in `tests/gpu/kernels/test_fused_glu.py`."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_swiglu_mul, softcapped_swiglu_mul_eager
from tests.common.fake_cuda import CudaLike

GATE_CAP, UP_CAP = 4.0, 25.0  # Inkling-2-Mini's mlp_gate_softcap and mlp_up_softcap.
_CONFIG = SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP)
_UPSTREAM = [
    pytest.param(Inkling2SoftcappedSwiGLU, id="inkling2"),
    pytest.param(Inkling2LoopSoftcappedSwiGLU, id="inkling2_loop"),
]


def _grid() -> tuple[torch.Tensor, torch.Tensor]:
    """Both signs, zero, and points inside, at and far past each cap."""
    values = torch.tensor(
        [-60.0, -UP_CAP, -9.0, -GATE_CAP, -1.0, -1e-3, 0.0, 1e-3, 1.0, GATE_CAP, 9.0, UP_CAP, 60.0],
        dtype=torch.float64,
    )
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


class _UncappedUp(nn.Module):
    """The same softcap attributes over a different combine: the resolver must read the math, not the names."""

    def __init__(self):
        super().__init__()
        self.gate_softcap = SimpleNamespace(softcap=GATE_CAP)
        self.up_softcap = SimpleNamespace(softcap=UP_CAP)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return (torch.tanh(gate / GATE_CAP) * GATE_CAP * torch.sigmoid(gate) * up).to(gate.dtype)


@pytest.mark.parametrize("upstream", _UPSTREAM)
def test_the_resolver_latches_each_inkling_activation_at_its_caps(upstream):
    module = upstream(_CONFIG)
    assert resolve_softcapped_swiglu_mul(module) == GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)
    generator = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        gate, up = (torch.randn(64, 96, generator=generator).mul(30).to(dtype) for _ in range(2))
        assert torch.equal(softcapped_swiglu_mul_eager(gate, up, GATE_CAP, UP_CAP), module(gate, up)), dtype


def test_the_resolver_refuses_anything_else():
    assert resolve_softcapped_swiglu_mul(_UncappedUp()) is None
    assert resolve_softcapped_swiglu_mul(torch.nn.functional.silu) is None
    assert resolve_softcapped_swiglu_mul("not-callable") is None


@pytest.mark.parametrize("upstream", _UPSTREAM)
def test_the_inkling_layer_latches_the_fused_combine_or_keeps_the_forward(upstream):
    module = upstream(_CONFIG)
    layer = SimpleNamespace()
    EPInkling2MoELayer._adopt_expert_compute(layer, None, SimpleNamespace(act_fn=module))
    assert layer.act_fn is module
    assert layer._fused_glu_mul == GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)

    other = _UncappedUp()
    EPInkling2MoELayer._adopt_expert_compute(layer, None, SimpleNamespace(act_fn=other))
    assert layer._fused_glu_mul == other.forward


class _RecordedKernel:
    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, *args) -> torch.Tensor:
        *tensors, combine = args
        self.calls.append(combine)
        plain = [t.as_subclass(torch.Tensor) for t in tensors]
        gate, up = plain if len(plain) == 2 else plain[0].chunk(2, dim=-1)
        return softcapped_swiglu_mul_eager(gate, up, combine.gate_cap, combine.up_cap)


def test_both_forms_hand_the_kernel_the_softcapped_tuple(monkeypatch):
    """A combine that lost a cap still returns a plausible tensor; only this tuple says which kernel it launched."""
    separate, packed = _RecordedKernel(), _RecordedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    gate, up = _grid()
    combine = GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)
    combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    expected = GluCombine(fused_glu._SOFTCAPPED_SWIGLU, gate_cap=GATE_CAP, up_cap=UP_CAP)
    assert separate.calls == packed.calls == [expected]


def _kernel_math(
    gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The Triton body in fp64. Deliberately not written in terms of the eager reference, which is the contract it is
    checked against."""
    tanh_gate, s, tanh_up = torch.tanh(gate / gate_cap), torch.sigmoid(gate), torch.tanh(up / up_cap)
    capped_gate, capped_up = tanh_gate * gate_cap, tanh_up * up_cap
    dgate = dout * capped_up * ((1.0 - tanh_gate * tanh_gate) * s + capped_gate * s * (1.0 - s))
    dup = dout * capped_gate * s * (1.0 - tanh_up * tanh_up)
    return capped_gate * s * capped_up, dgate, dup


@pytest.mark.parametrize("caps", [(GATE_CAP, UP_CAP), (UP_CAP, GATE_CAP)], ids=["mini", "swapped"])
def test_the_kernel_body_reproduces_the_eager_output_and_gradients(caps):
    """The eager reference runs in fp32, so the tolerances absorb its rounding; a wrong derivative term is O(1) off on
    the grid's rows inside the caps."""
    gate, up = _grid()
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, *caps, dout=dout)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    eager_out = softcapped_swiglu_mul_eager(eager_gate, eager_up, *caps)
    (eager_out * dout).sum().backward()
    torch.testing.assert_close(out, eager_out.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dup, eager_up.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
