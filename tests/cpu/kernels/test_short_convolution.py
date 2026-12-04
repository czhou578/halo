"""Inkling 2's short-convolution kernels on the CPU tier: under Triton's interpreter, in a fresh process, values and
gradients against the fp64 oracle and each step's launches against the load-time warm-up; in process, the layouts the
warm-up reads off a model, the knob, and the per-forward mask and document positions the kernel reads."""

import pytest
import torch

from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    _kernel_mask,
    _kernel_positions,
    apply_inkling2_patches,
    short_convolution_layouts,
    warm_inkling2_short_convolutions,
)
from halo.models.kernel_warmups import _warmups
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.repo import probe_findings
from tests.common.short_convolution_reference import packed_positions
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_SHORT_CONVOLUTION_KERNEL"

_MARKER = "SHORT_CONVOLUTION_FINDINGS:"


def _probe(function: str) -> str:
    return f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.short_convolution_reference import {function}
print({_MARKER!r} + "|".join({function}()))
"""


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()


def _mini():
    torch.manual_seed(0)
    return tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])


def test_the_kernels_match_the_fp64_reference():
    """Static and dynamic layouts off every tile, plain, padded and packed rows, with and without weight gradients."""
    assert probe_findings(_probe("interpreted_kernel_findings"), _MARKER) == []


def test_the_warm_up_covers_every_step_launch():
    """One token, padding, packing, a weight gradient and either input dtype run the binaries the warm-up compiled."""
    assert probe_findings(_probe("launch_key_findings"), _MARKER) == []


def test_the_layouts_name_each_static_and_dynamic_convolution():
    """The post-sublayer convolutions at the hidden size, the sliding layers' K/V at their width, the full layers'
    dynamic K/V per head."""
    config = TINY_INKLING2_LOOP_TEXT
    model = _mini()
    kv_kernel_size = model.config.sconv_kernel_size
    assert short_convolution_layouts(model) == {
        (config["hidden_size"], model.config.conv_kernel_size, None),
        (config["swa_num_key_value_heads"] * config["swa_head_dim"], kv_kernel_size, None),
        (config["num_key_value_heads"] * config["head_dim"], kv_kernel_size, config["num_key_value_heads"]),
    }


def test_the_patches_register_the_warm_up():
    assert warm_inkling2_short_convolutions in _warmups


def test_the_warm_up_compiles_each_layout_and_dtype_and_nothing_with_the_knob_off(monkeypatch):
    calls = []
    monkeypatch.setattr(inkling2, "warm_short_convolution_kernels", lambda *args, **kwargs: calls.append(kwargs))
    model = _mini()
    monkeypatch.setenv(KNOB, "0")
    warm_inkling2_short_convolutions(model, torch.device("cpu"))
    assert calls == []
    monkeypatch.setenv(KNOB, "1")
    warm_inkling2_short_convolutions(model, torch.device("cpu"))
    # Two static layouts at two input dtypes; the dynamic one at two input and two per-token-weight dtypes.
    assert len(calls) == 2 * 2 + 4
    assert sum("num_heads" in kwargs for kwargs in calls) == 4


def test_a_cpu_forward_never_reaches_the_kernel(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the kernel ran on CPU")

    monkeypatch.setattr(inkling2, "short_convolution", refuse)
    monkeypatch.setattr(inkling2, "dynamic_short_convolution", refuse)
    model = _mini()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 24))
    model(input_ids=input_ids, position_ids=packed_positions((10, 14)), use_cache=False).logits.sum().backward()


def test_the_kernel_mask_is_converted_once_per_forward():
    conv_mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    mask = _kernel_mask(conv_mask)
    assert mask.dtype == torch.float32 and torch.equal(mask, conv_mask.float())
    assert _kernel_mask(conv_mask) is mask
    assert _kernel_mask(None) is None


def _convolution(positions):
    convolution = _mini().model.layers[0].post_attention_convolution
    convolution.document_positions = positions
    return convolution


def test_the_kernel_reads_document_positions_only_on_a_packed_row():
    hidden = torch.zeros(1, 24, 4)
    assert _kernel_positions(_convolution(None), hidden) is None
    assert _kernel_positions(_convolution(torch.arange(24).unsqueeze(0)), hidden) is None
    packed = packed_positions((10, 14))
    assert torch.equal(_kernel_positions(_convolution(packed), hidden), packed[0])
    with pytest.raises(ValueError, match="A batch of 2 rows shares one position_ids row that restarts"):
        _kernel_positions(_convolution(packed), torch.zeros(2, 24, 4))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
