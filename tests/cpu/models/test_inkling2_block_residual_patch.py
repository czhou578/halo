"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls off CUDA;
``apply_inkling2_patches`` installs it and registers a warm-up of the fused kernel for every residual layout."""

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import attention_residual
from halo.models import kernel_warmups
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
    attention_residual_layouts,
    warm_inkling2_attention_residuals,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

Inkling2BlockAttentionResidual = inkling2_modeling.Inkling2BlockAttentionResidual

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


def _no_kernel(*_args):
    raise AssertionError("a CPU residual reached the fused kernel")


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks, monkeypatch):
    """With the kernel's knob on, as by default: a CPU call runs the matmuls."""
    monkeypatch.setenv("HALO_ATTENTION_RESIDUAL_KERNEL", "1")
    monkeypatch.setattr(attention_residual._AttentionResidual, "apply", _no_kernel)
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_apply_installs_the_residual_patch():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward
    assert warm_inkling2_attention_residuals in kernel_warmups._warmups


def _query_count(module, hidden: int) -> int:
    """How many queries ``module``'s forward attends with, read off its output."""
    block_states, partial = torch.randn(1, 2, 1, hidden), torch.randn(1, 2, hidden)
    if isinstance(module, loop_modeling.Inkling2LoopMessageAttentionResidual):
        return module(block_states, partial, 0).shape[-2]
    return len(module(block_states, partial))


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_warmup_covers_every_residual_layout(family):
    """The warm-up compiles one kernel per layout, so a residual whose query count or eps it misread would compile
    mid-run: each module's layout, read off its own forward, must be one it warms."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    residuals = (
        inkling2_modeling.Inkling2BlockAttentionResidual,
        loop_modeling.Inkling2LoopBlockAttentionResidual,
        loop_modeling.Inkling2LoopMessageAttentionResidual,
    )
    hidden = model.config.hidden_size
    with torch.no_grad():
        seen = {
            (hidden, _query_count(module, hidden), module.norm.eps)
            for module in model.modules()
            if isinstance(module, residuals)
        }
    assert seen == attention_residual_layouts(model)
    if family == "inkling2_loop_text":
        assert (hidden, 4, model.model.message_input.norm.eps) in seen


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
