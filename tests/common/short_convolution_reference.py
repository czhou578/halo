"""Inkling 2's short convolutions in fp64 from upstream's formula, the oracle both test tiers hold the fused kernels to,
and the interpreted checks the CPU tier runs under ``TRITON_INTERPRET=1``: values and gradients at shapes off every
tile, and each launch a step brings against the load-time warm-up's binaries."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import short_convolution as kernels
from halo.kernels.short_convolution import dynamic_short_convolution, short_convolution
from halo.models.families.inkling2 import warm_inkling2_short_convolutions
from tests.common.triton_launch_keys import recorded_launch_keys

KERNELS = (
    kernels._short_conv_fwd_kernel,
    kernels._short_conv_bwd_kernel,
    kernels._dynamic_conv_fwd_kernel,
    kernels._dynamic_conv_bwd_kernel,
)


class Case(NamedTuple):
    name: str
    batch: int
    seq_len: int
    padded: bool
    # Document lengths of one packed row, or None for one document per row.
    documents: tuple[int, ...] | None
    trainable_weights: bool


def packed_positions(documents: tuple[int, ...], device=None) -> torch.Tensor:
    return torch.cat([torch.arange(n, device=device) for n in documents]).unsqueeze(0)


def padding_mask(batch: int, seq_len: int, device=None) -> torch.Tensor:
    """Row 0 right-padded and every other row left-padded, by a third of the row, as a collator's 2D mask."""
    mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
    cut = max(1, seq_len // 3)
    mask[0, seq_len - cut :] = 0
    mask[1:, :cut] = 0
    return mask


def _reference(x, taps, mask, positions, divisor) -> torch.Tensor:
    """``(x + sum_lag taps[lag] * (x * mask)[t - lag]) / divisor`` in fp64, each tap reading only as far back as the
    token's offset in its row and, on a packed row, its position in its document."""
    x = x.double()
    source = x if mask is None else x * mask[..., None].double()
    seq_len = x.shape[1]
    reach = torch.arange(seq_len, device=x.device)
    if positions is not None:
        reach = torch.minimum(reach, positions[0])
    out = x
    for lag, weight in enumerate(taps):
        shifted = F.pad(source, (0, 0, lag, 0))[:, :seq_len]
        out = out + weight.double() * shifted * (reach >= lag)[None, :, None]
    return out / divisor


def reference_short_convolution(x, weight, mask, positions) -> torch.Tensor:
    """:func:`short_convolution`'s contract over a ``[channels, K]`` weight whose last tap weights the current token."""
    kernel_size = weight.shape[-1]
    taps = [weight[:, kernel_size - 1 - lag] for lag in range(kernel_size)]
    return _reference(x, taps, mask, positions, (kernel_size + 1) ** 0.5)


def reference_dynamic_short_convolution(x, dynamic, static_weight, num_heads, mask, positions) -> torch.Tensor:
    """:func:`dynamic_short_convolution`'s contract, as upstream builds ``static.T.view(heads, -1, K) + dynamic``."""
    batch, seq_len, channels = x.shape
    kernel_size = static_weight.shape[0]
    per_token = dynamic.double().view(batch, seq_len, num_heads, 1, kernel_size)
    weights = static_weight.double().T.view(num_heads, -1, kernel_size) + per_token
    taps = [weights[..., lag].reshape(batch, seq_len, channels) for lag in range(kernel_size)]
    return _reference(x, taps, mask, positions, (2 * kernel_size + 1) ** 0.5)


def case_inputs(case: Case, channels: int, kernel_size: int, num_heads: int | None, dtype, device, seed: int = 0):
    """``(x, weight, dynamic or None, mask, positions)``, the leaves requiring grad, the mask fp32 as the kernel reads it."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device=device, generator=generator) * scale

    x = randn(case.batch, case.seq_len, channels).to(dtype).requires_grad_()
    if num_heads is None:
        weight = randn(channels, kernel_size, scale=0.5)
        dynamic = None
    else:
        weight = randn(kernel_size, channels, scale=0.5)
        dynamic = randn(case.batch, case.seq_len, num_heads * kernel_size, scale=0.5).to(dtype).requires_grad_()
    weight.requires_grad_(case.trainable_weights)
    mask = padding_mask(case.batch, case.seq_len, device).float() if case.padded else None
    positions = None if case.documents is None else packed_positions(case.documents, device)
    return x, weight, dynamic, mask, positions


def run_kernel(x, weight, dynamic, num_heads, mask, positions) -> torch.Tensor:
    if dynamic is None:
        return short_convolution(x, weight, mask, None if positions is None else positions[0])
    return dynamic_short_convolution(x, dynamic, weight, num_heads, mask, None if positions is None else positions[0])


def run_reference(x, weight, dynamic, num_heads, mask, positions) -> torch.Tensor:
    if dynamic is None:
        return reference_short_convolution(x, weight, mask, positions)
    return reference_dynamic_short_convolution(x, dynamic, weight, num_heads, mask, positions)


def outputs_and_gradients(run, x, weight, dynamic, num_heads, mask, positions) -> dict[str, torch.Tensor]:
    """The output and every leaf's gradient under a fixed cotangent."""
    leaves = {"input": x, "weight": weight, "dynamic": dynamic}
    leaves = {name: leaf for name, leaf in leaves.items() if leaf is not None and leaf.requires_grad}
    out = run(x, weight, dynamic, num_heads, mask, positions)
    cotangent = torch.randn(out.shape, device=out.device, generator=torch.Generator(out.device).manual_seed(7))
    grads = torch.autograd.grad((out * cotangent.to(out.dtype)).sum(), list(leaves.values()))
    return {"output": out.detach(), **{f"{name} grad": grad for name, grad in zip(leaves, grads, strict=True)}}


# Off the 32-row and 128-channel tiles, a document shorter than the taps, and enough rows for two weight-gradient
# programs.
INTERPRETED_CASES = (
    Case("plain", 2, 37, False, None, False),
    Case("padded", 3, 19, True, None, True),
    Case("packed", 1, 300, False, (1, 2, 150, 147), True),
)
# (channels, kernel size, heads): a static layout off the channel tile, and a dynamic one with a head off a power of 2.
INTERPRETED_LAYOUTS = ((40, 4, None), (40, 3, None), (60, 4, 3))


def interpreted_kernel_findings() -> list[str]:
    """Each output or gradient of the kernels, in fp32, more than 1e-5 relative off the fp64 reference. Under
    ``TRITON_INTERPRET=1``."""
    findings = []
    for case in INTERPRETED_CASES:
        for channels, kernel_size, num_heads in INTERPRETED_LAYOUTS:
            inputs = case_inputs(case, channels, kernel_size, num_heads, torch.float32, torch.device("cpu"))
            x, weight, dynamic, mask, positions = inputs
            got = outputs_and_gradients(run_kernel, x, weight, dynamic, num_heads, mask, positions)
            want = outputs_and_gradients(run_reference, x, weight, dynamic, num_heads, mask, positions)
            if got.keys() != want.keys():
                findings.append(f"{case.name} {channels}x{kernel_size}: gradients {sorted(got)} vs {sorted(want)}")
                continue
            for name, value in got.items():
                expected = want[name]
                gap = ((value.double() - expected).abs().max() / expected.abs().max().clamp(min=1e-12)).item()
                if value.dtype != x.dtype or gap > 1e-5:
                    findings.append(
                        f"{case.name}, {channels} channels, K={kernel_size}, heads={num_heads}: {name} "
                        f"{value.dtype}, {gap:.2e} off fp64"
                    )
    return findings


def _model_convolutions() -> torch.nn.ModuleList:
    """A static and a dynamic convolution at Inkling-2-Mini's widths, at its K of 4."""
    return torch.nn.ModuleList(
        [
            loop_modeling.Inkling2LoopShortConvolution(2304, 4, layer_idx=0, conv_idx=2),
            loop_modeling.Inkling2LoopShortConvolution(1024, 4, layer_idx=0, conv_idx=0),
            loop_modeling.Inkling2LoopDynamicShortConvolution(1024, 2304, 8, 4, layer_idx=5, conv_idx=0),
        ]
    )


def launch_key_findings() -> list[str]:
    """Each launch at a step's shapes, dtypes, padding and packing whose Triton specialization the load-time warm-up
    did not compile, which a GPU would compile mid-step. Under ``TRITON_INTERPRET=1``."""
    model = _model_convolutions()
    device = torch.device("cpu")
    with recorded_launch_keys(KERNELS) as launches:
        warm_inkling2_short_convolutions(model, device)
        # A key holds lists, so it is compared by its repr.
        warm = {(name, repr(key)) for name, _, key in launches}
        launches.clear()
        for dtype in (torch.bfloat16, torch.float32):
            for case in (
                Case("one token", 1, 1, False, None, False),
                Case("padded", 3, 17, True, None, True),
                Case("packed", 1, 33, False, (1, 32), False),
            ):
                for channels, num_heads in ((2304, None), (1024, None), (1024, 8)):
                    x, weight, dynamic, mask, positions = case_inputs(case, channels, 4, num_heads, dtype, device)
                    outputs_and_gradients(run_kernel, x, weight, dynamic, num_heads, mask, positions)
    return sorted(
        {
            f"{name} launched a binary the warm-up did not compile"
            for name, _, key in launches
            if (name, repr(key)) not in warm
        }
    )
