"""Inkling 2's attention projections with their head norms routed to the fused kernel: off CUDA they are upstream's
projections bit for bit and never reach the kernel; each norm module resolves to the kernel's norm with its own
constants; ``apply_inkling2_patches`` installs the forwards and a warm-up whose layouts are those a forward runs."""

import importlib.util

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import head_norm
from halo.kernels.head_norm import HeadNorm
from halo.models import kernel_warmups
from halo.models.families.inkling2 import (
    _key_value_projection_forward,
    _query_projection_forward,
    _resolve_head_norm,
    apply_inkling2_patches,
    head_norm_layouts,
    warm_inkling2_head_norms,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

HIDDEN, HEADS, WIDTH, TOKENS = 64, 4, 16, 7


def _pristine(modeling):
    """A second execution of ``modeling``, whose classes keep the forwards transformers ships: the patch replaces the
    imported classes' forwards process-wide, so an earlier test in the session may have installed it."""
    spec = importlib.util.find_spec(modeling.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


PRISTINE = {inkling2_modeling: _pristine(inkling2_modeling), loop_modeling: _pristine(loop_modeling)}
PREFIXES = {inkling2_modeling: "Inkling2", loop_modeling: "Inkling2Loop"}


def _classes(*names: str) -> tuple[type, ...]:
    """Each family's copy of each named class."""
    return tuple(getattr(modeling, f"{prefix}{name}") for modeling, prefix in PREFIXES.items() for name in names)


NORMS = _classes("L2Clip", "ScaledL2Clip", "LogScaledL2Clip", "UnweightedRMSNorm")
NORM_OWNERS = _classes("QueryProjection", "KeyValueProjection", "RelativePositionBias")


def _config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        hidden_size=HIDDEN,
        head_dim=WIDTH,
        swa_head_dim=WIDTH,
        qk_l2_clip_threshold=3.0,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=4,
    )


def _no_kernel(*_args):
    raise AssertionError("a CPU call reached the fused kernel")


def _projection(modeling, kind: str) -> torch.nn.Module:
    torch.manual_seed(0)
    prefix = PREFIXES[modeling]
    if kind.startswith("query"):
        module = getattr(modeling, f"{prefix}QueryProjection")(
            _config(), HEADS, WIDTH, log_scaling=kind == "query_full"
        )
    else:
        module = getattr(modeling, f"{prefix}KeyValueProjection")(_config(), HEADS, WIDTH, 0, 0, is_key=kind == "key")
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("scale"):
                param.uniform_(0.5, 2.0)
    return module


@pytest.mark.parametrize("modeling", [inkling2_modeling, loop_modeling], ids=["inkling2", "inkling2_loop"])
@pytest.mark.parametrize("kind", ["query_sliding", "query_full", "key", "value"])
def test_a_cpu_call_is_the_upstream_projection(modeling, kind, monkeypatch):
    """With the kernel's knob on, as by default: a CPU call runs the norm module and matches upstream's forward, output
    and input gradient, with states on both sides of the clip and positions past the log scale's floor."""
    monkeypatch.setenv("HALO_HEAD_NORM_KERNEL", "1")
    monkeypatch.setattr(head_norm._HeadNormFunction, "apply", _no_kernel)
    module = _projection(modeling, kind)
    query = kind.startswith("query")
    upstream = getattr(PRISTINE[modeling], type(module).__name__).forward
    scales = torch.logspace(-1, 1, TOKENS)[None, :, None]
    position_ids = torch.arange(TOKENS).unsqueeze(0) * 3
    results = []
    for forward in (upstream, _query_projection_forward if query else _key_value_projection_forward):
        hidden = (torch.randn(2, TOKENS, HIDDEN, generator=torch.Generator().manual_seed(1)) * scales).requires_grad_()
        out = forward(module, hidden, position_ids) if query else forward(module, hidden)
        out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(2)))
        results.append((out.detach(), hidden.grad))
    (expected, expected_grad), (actual, actual_grad) = results
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


@pytest.mark.parametrize("modeling", [inkling2_modeling, loop_modeling], ids=["inkling2", "inkling2_loop"])
def test_each_norm_resolves_to_its_kernel_norm(modeling):
    config = _config()
    prefix = PREFIXES[modeling]
    log_scaled = getattr(modeling, f"{prefix}LogScaledL2Clip")(config, HEADS, WIDTH, 5.0)
    scaled = getattr(modeling, f"{prefix}ScaledL2Clip")(HEADS, WIDTH, 6.0)
    assert _resolve_head_norm(log_scaled) == (HeadNorm.l2_clip(5.0, 0.1, 4), log_scaled.scale)
    assert _resolve_head_norm(scaled) == (HeadNorm.l2_clip(6.0), scaled.scale)
    assert _resolve_head_norm(getattr(modeling, f"{prefix}L2Clip")(7.0)) == (HeadNorm.l2_clip(7.0), None)
    assert _resolve_head_norm(getattr(modeling, f"{prefix}UnweightedRMSNorm")(1e-5)) == (HeadNorm.rms(1e-5), None)
    assert _resolve_head_norm(torch.nn.LayerNorm(WIDTH)) is None


def test_apply_installs_the_projections_and_the_warmup():
    apply_inkling2_patches()
    for modeling, prefix in PREFIXES.items():
        assert getattr(modeling, f"{prefix}QueryProjection").forward is _query_projection_forward
        assert getattr(modeling, f"{prefix}KeyValueProjection").forward is _key_value_projection_forward
    assert warm_inkling2_head_norms in kernel_warmups._warmups


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_warmup_covers_every_head_norm_a_forward_runs(family):
    """The warm-up compiles one kernel per layout, so a norm whose width or constants it misread would compile
    mid-run: each norm call of a forward, read off its input, must be a layout it warms, and every kind is seen."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    seen = set()

    def record(norm, args, _output):
        head, scale = _resolve_head_norm(norm)
        seen.add((head, args[0].shape[-1], scale is not None))

    hooks = [
        module.norm.register_forward_hook(record)
        for module in model.modules()
        if isinstance(module, NORM_OWNERS) and isinstance(module.norm, NORMS)
    ]
    try:
        with torch.no_grad():
            model(input_ids=torch.randint(3, 100, (1, 24)))
    finally:
        for hook in hooks:
            hook.remove()
    assert seen == head_norm_layouts(model)
    assert {(head.kind, head.log_alpha is not None, scaled) for head, _, scaled in seen} == {
        (0, True, True),
        (0, False, True),
        (0, False, False),
        (1, False, False),
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
