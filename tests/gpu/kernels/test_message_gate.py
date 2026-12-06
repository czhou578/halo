#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels against the eager gate, at Mini's width over strided bf16 and fp32 inputs:
output and every input and weight gradient as close to an fp64 reference as eager, also at the row's largest shapes.
A wrapped projection keeps the eager ``tanh``, the tiny Inkling-2-Mini trains alike with the kernels on, the peak
stays at or below eager's, saved-tensor copies change no gradient, and the warm-up leaves nothing to compile."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import message_gate
from halo.models.families.inkling2 import _message_gate_forward, apply_inkling2_patches, warm_inkling2_message_gates
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
HIDDEN = 2304  # Inkling-2-Mini
KNOB = "HALO_MESSAGE_GATE_KERNEL"
# Two rows of an odd length, so the last program runs a partial set of rows.
BATCH, TOKENS = 2, 1031
BF16, FP32 = torch.bfloat16, torch.float32
# (hidden state, message, down_proj, gate projections): the run dtype's hidden state and fp32 messages with the gate
# projections pinned to fp32 or cast, and an fp32 run.
CASES = (
    (BF16, FP32, BF16, FP32),
    (BF16, FP32, BF16, BF16),
    (BF16, BF16, BF16, BF16),
    (FP32, FP32, FP32, FP32),
    (FP32, FP32, BF16, FP32),
)
KERNELS = (
    message_gate._gate_input_fwd_kernel,
    message_gate._gate_input_bwd_kernel,
    message_gate._gate_output_fwd_kernel,
    message_gate._gate_output_bwd_kernel,
)
# The reference row's largest shapes: 8k at batch 6 and 32k at batch 1.
JUDGED_SHAPES = ((6, 8192), (1, 32768))


def _gate(down_dtype, gate_dtype) -> torch.nn.Module:
    defaults = Inkling2LoopTextConfig()
    config = SimpleNamespace(
        hidden_size=HIDDEN, rms_norm_eps=defaults.rms_norm_eps, loop_gate_rank=defaults.loop_gate_rank
    )
    torch.manual_seed(0)
    gate = loop_modeling.Inkling2LoopMessageGate(config).to(DEV)
    # Trained gates are far from zero: std 1/sqrt(fan_in) * 3 puts tanh across its range.
    for linear in (gate.down_proj, gate.forget_gate_proj, gate.message_gate_proj):
        torch.nn.init.normal_(linear.weight, std=3 * linear.in_features**-0.5)
    gate.down_proj.to(down_dtype)
    gate.forget_gate_proj.to(gate_dtype)
    gate.message_gate_proj.to(gate_dtype)
    return gate


def _inputs(hidden_dtype, message_dtype, batch=BATCH, tokens=TOKENS):
    """``(hidden leaf, hidden state, message leaf, message)``: the hidden state the first of a ``[..., 2, hidden]``
    stack as a block residual hands it, the message the second of a ``[..., 4, hidden]`` stack."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    hidden_leaf = (torch.randn(batch, tokens, 2, HIDDEN, device=DEV, generator=generator) * 3).to(hidden_dtype)
    message_leaf = torch.randn(batch, tokens, 4, HIDDEN, device=DEV, generator=generator).to(message_dtype)
    hidden_leaf.requires_grad_()
    message_leaf.requires_grad_()
    return hidden_leaf, hidden_leaf[..., 0, :], message_leaf, message_leaf.unbind(-2)[1]


def _probe(shape) -> torch.Tensor:
    return torch.randn(shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(2))


def _weights(gate) -> tuple[torch.Tensor, ...]:
    return gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight


def _run(gate, hidden_leaf, hidden, message_leaf, message, knob: str) -> tuple[torch.Tensor, ...]:
    """``(output, hidden grad, message grad, *weight grads)`` under a fixed probe, the knob at ``knob``."""
    os.environ[KNOB] = knob
    try:
        leaves = (hidden_leaf, message_leaf, *_weights(gate))
        for leaf in leaves:
            leaf.grad = None
        out = _message_gate_forward(gate, hidden, message)
        (out * _probe(out.shape)).sum().backward()
        grads = [torch.zeros_like(leaf) if leaf.grad is None else leaf.grad.clone() for leaf in leaves]
        return out.detach(), *grads
    finally:
        os.environ.pop(KNOB)


def _reference(gate, hidden_leaf, message_leaf) -> tuple[torch.Tensor, ...]:
    """:func:`_run`'s tensors in fp64, from upstream's formula on the weights at their dtypes' values."""
    hidden_leaf = hidden_leaf.detach().double().requires_grad_()
    message_leaf = message_leaf.detach().double().requires_grad_()
    down, forget, gain = (w.detach().double().requires_grad_() for w in _weights(gate))
    hidden, message = hidden_leaf[..., 0, :], message_leaf[..., 1, :]

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + gate.norm.eps)

    gate_hidden = torch.cat([norm(hidden), norm(message)], dim=-1) @ down.T
    out = (1 - torch.tanh(gate_hidden @ forget.T)) * hidden + torch.tanh(gate_hidden @ gain.T) * message
    (out * _probe(out.shape)).sum().backward()
    return out.detach(), hidden_leaf.grad, message_leaf.grad, down.grad, forget.grad, gain.grad


def check_matches_eager(case, batch=BATCH, tokens=TOKENS, *, kernel_tanh=True) -> None:
    """The kernels' output and every gradient sit as close to an fp64 reference as the eager gate's: both sum in fp32
    in different orders, so neither matches the other bit for bit."""
    hidden_dtype, message_dtype, down_dtype, gate_dtype = case
    gate = _gate(down_dtype, gate_dtype)
    handle = None if kernel_tanh else gate.forget_gate_proj.register_forward_hook(lambda *args: None)
    hidden_leaf, hidden, message_leaf, message = _inputs(hidden_dtype, message_dtype, batch, tokens)
    inputs = (gate, hidden_leaf, hidden, message_leaf, message)
    with (
        patch.object(message_gate._GateInput, "apply", wraps=message_gate._GateInput.apply) as fused_input,
        patch.object(message_gate._GateOutput, "apply", wraps=message_gate._GateOutput.apply) as fused_output,
    ):
        kernel = _run(*inputs, "1")
        assert fused_input.call_count == 1, "the input kernel did not run with the knob on"
        assert fused_output.call_count == int(kernel_tanh), "the output kernel ran against the projections' wrapping"
        eager = _run(*inputs, "0")
        assert fused_input.call_count == 1 and fused_output.call_count == int(kernel_tanh), "a kernel ran knob off"
    if handle is not None:
        handle.remove()
    reference = _reference(gate, hidden_leaf, message_leaf)
    names = ("output", "hidden grad", "message grad", "down_proj grad", "forget grad", "gain grad")
    for name, got, want, exact in zip(names, kernel, eager, reference, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape, name
        kernel_error = (got.double() - exact).abs().max().item()
        eager_error = (want.double() - exact).abs().max().item()
        floor = 1e-6 * exact.abs().max().item()
        log(f"    {name}: kernel {kernel_error:.2e}, eager {eager_error:.2e} off fp64")
        assert kernel_error <= 2 * eager_error + floor, f"{name}: kernel {kernel_error:.3g}, eager {eager_error:.3g}"
    assert not kernel[1][..., 1, :].any(), "a gradient reached the hidden stack's other slice"
    del inputs, hidden_leaf, hidden, message_leaf, message, kernel, eager, reference
    torch.cuda.empty_cache()


def check_the_tiny_model_trains_alike() -> None:
    """The tiny Inkling-2-Mini in fp32, its sliding looped layers sharing one hidden norm across their q, k and v gates
    on the eager path: logits and every parameter gradient agree with the kernels on."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model = model.to(DEV).train()
    input_ids = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV, generator=torch.Generator(DEV))
    results = {}
    for knob in ("0", "1"):
        os.environ[KNOB] = knob
        try:
            with (
                patch.object(message_gate._GateInput, "apply", wraps=message_gate._GateInput.apply) as fused_input,
                patch.object(message_gate._GateOutput, "apply", wraps=message_gate._GateOutput.apply) as fused_output,
            ):
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=input_ids, use_cache=False).logits
                logits.float().square().mean().backward()
            calls = (fused_input.call_count, fused_output.call_count)
            if knob == "1":
                assert all(calls), f"the kernels did not run in the tiny model: {calls} calls"
            else:
                assert not any(calls), f"a kernel ran with the knob off: {calls} calls"
            grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
            results[knob] = logits.detach(), grads
        finally:
            os.environ.pop(KNOB)
    (eager_logits, eager_grads), (kernel_logits, kernel_grads) = results["0"], results["1"]
    gap = ((kernel_logits - eager_logits).abs().max() / eager_logits.abs().max()).item()
    assert eager_grads.keys() == kernel_grads.keys()
    worst = max(
        eager_grads,
        key=lambda n: ((kernel_grads[n] - eager_grads[n]).abs().max() / eager_grads[n].abs().max().clamp(min=1e-6)),
    )
    grad_gap = ((kernel_grads[worst] - eager_grads[worst]).abs().max() / eager_grads[worst].abs().max()).item()
    log(f"  tiny model: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({worst})")
    assert gap < 1e-4 and grad_gap < 1e-4, (gap, grad_gap, worst)


def check_saved_copies_give_the_same_gradients() -> None:
    """Under ``save_on_cpu``, which hands the backward contiguous copies of strided inputs, every gradient is the one
    the kernels give on the saved views themselves."""
    gate = _gate(BF16, FP32)
    hidden_leaf, hidden, message_leaf, message = _inputs(BF16, FP32)
    direct = _run(gate, hidden_leaf, hidden, message_leaf, message, "1")
    with torch.autograd.graph.save_on_cpu():
        copied = _run(gate, hidden_leaf, hidden, message_leaf, message, "1")
    for name, a, b in zip(("output", "hidden", "message", "down", "forget", "gain"), direct, copied, strict=True):
        torch.testing.assert_close(b, a, rtol=0, atol=0, msg=lambda m, name=name: f"{name}: {m}")


def check_peak_memory_at_or_below_eager() -> None:
    """One gate's forward and backward at 8k tokens, frozen weights as under LoRA: the kernels' peak above their
    inputs is at most the eager gate's."""
    gate = _gate(BF16, FP32).requires_grad_(False)
    hidden_leaf, hidden, message_leaf, message = _inputs(BF16, FP32, 1, 8192)
    peaks = {}
    for knob in ("0", "1"):
        # The previous run's input gradients are freed first, so they count in neither base nor peak.
        hidden_leaf.grad = message_leaf.grad = None
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run(gate, hidden_leaf, hidden, message_leaf, message, knob)
        torch.cuda.synchronize()
        peaks[knob] = (torch.cuda.max_memory_allocated() - base) / 2**20
    log(f"    peak above inputs: eager {peaks['0']:.1f} MiB, kernels {peaks['1']:.1f} MiB")
    assert peaks["1"] <= peaks["0"], peaks


def _compiled_binaries() -> list[int]:
    return [sum(len(cache[0]) for cache in kernel.device_caches.values()) for kernel in KERNELS]


def check_the_warmup_leaves_no_compile() -> None:
    """After the load-time warm-up, no row count, row stride or dtype a step brings compiles a binary."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    gate = _gate(BF16, FP32)
    warm_inkling2_message_gates(torch.nn.ModuleList([gate]))
    warm = _compiled_binaries()
    assert all(warm), "the warm-up compiled nothing"
    for tokens in (1, 17, TOKENS):
        for case in CASES:
            hidden_dtype, message_dtype, down_dtype, gate_dtype = case
            gate.down_proj.to(down_dtype)
            gate.forget_gate_proj.to(gate_dtype)
            gate.message_gate_proj.to(gate_dtype)
            hidden_leaf, hidden, message_leaf, message = _inputs(hidden_dtype, message_dtype, 1, tokens)
            _run(gate, hidden_leaf, hidden, message_leaf, message, "1")
            _run(gate, hidden_leaf, hidden_leaf[..., 1, :].contiguous(), message_leaf, message.contiguous(), "1")
    assert _compiled_binaries() == warm, (
        f"a step compiled a binary after the warm-up: {warm} -> {_compiled_binaries()}"
    )


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for case in CASES:
        label = ",".join(str(dtype).removeprefix("torch.") for dtype in case)
        record_check(checks, f"matches_eager[{label}]", lambda: check_matches_eager(case))
    record_check(checks, "wrapped_projection", lambda: check_matches_eager(CASES[0], kernel_tanh=False))
    for batch, tokens in JUDGED_SHAPES:
        record_check(checks, f"judged_shape[{batch}x{tokens}]", lambda: check_matches_eager(CASES[0], batch, tokens))
    record_check(checks, "tiny_model_trains_alike", check_the_tiny_model_trains_alike)
    record_check(checks, "saved_copies_same_gradients", check_saved_copies_give_the_same_gradients)
    record_check(checks, "peak_at_or_below_eager", check_peak_memory_at_or_below_eager)
    record_check(checks, "warmup_leaves_no_compile", check_the_warmup_leaves_no_compile)
    log(f"  {sum(checks.values())}/{len(checks)} checks passed")
    return {"checks": checks}


if __name__ == "__main__":
    run()
