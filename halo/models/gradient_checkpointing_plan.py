"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes, but for ``layer_input_tokens``. ``head_phase_peak`` is the peak before the first backward recompute,
    ``backward_peak`` before the optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves
    allocated (its uncheckpointed saved set), ``non_torch_bytes`` the memory outside the allocator (CUDA context,
    DeepEP and NCCL buffers) and ``layer_input_tokens`` the most tokens one micro-batch carried into a layer (the
    world reading takes the MIN over the ranks of each rank's most)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    layer_input_tokens: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for.
    ``layer_passes`` holds each plan layer's calls per forward (:func:`~halo.models.introspection.loops.layer_passes`)
    and ``micro_batch_tokens`` the most tokens a micro-batch can carry (``per_device_train_batch_size`` ×
    ``max_length``), None without a ``max_length``. It ignores ``cp_size``: a CP rank's layer sees a shard of the
    sequence, never the whole bound, so unpacked rows under CP stay fully checkpointed. ``plans_unpacked_rows`` is
    the trainer's word that one row is one sequence of at most ``max_length`` tokens per forward (SFT); preference
    and reward trainers concatenate a pair into one forward, so ``max_length`` does not bound their micro-batch."""

    num_layers: int
    layer_passes: tuple[int, ...]
    micro_batch_tokens: int | None
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    plans_unpacked_rows: bool = False
    fingerprint: dict[str, Any] = field(default_factory=dict)
    # Per plan layer, the bytes per token one checkpointed call keeps for its recompute while the run's first-pass
    # keeps are on (``halo.models.gradient_checkpointing.FirstPassKeep``); empty without a registered keep.
    kept_bytes_per_token: tuple[int, ...] = ()


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    # Whether the checkpointed layers keep first-pass results for their recompute.
    keeps_first_pass: bool = False


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and not ctx.plans_unpacked_rows:
        reasons.append(
            "the collator does not pack the rows and the trainer is not SFT: a preference or reward trainer carries "
            "each pair in one forward (DPO concatenates chosen and rejected), so max_length bounds no micro-batch"
        )
    elif not ctx.packed_rows and ctx.micro_batch_tokens is None:
        reasons.append(
            "the collator does not pack the rows and max_length is unset, so no micro-batch shape bounds the others "
            "(SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.num_layers and len(ctx.layer_passes) != ctx.num_layers:
        reasons.append(
            f"the config gives {len(ctx.layer_passes)} layers' calls per forward for {ctx.num_layers} text decoder "
            "layers, so an unchecked layer's activation sets cannot be priced"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def is_checkpointed(index: int, every_n_layers: int) -> bool:
    """transformers' ``index % k == 0`` rule; no layer for off."""
    return every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0


def predict_peak(step: StepMemory, layer_passes: Sequence[int], every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more per call through
    the forward and the backward, once per pass for a looped layer, and with no layer checkpointed the backward loses
    its recompute; the optimizer phase, after the activations are freed, is the same under every policy. The step is
    measured with every first-pass keep off; :func:`kept_bytes` prices one."""
    checkpointed = checkpointed_layer_count(len(layer_passes), every_n_layers)
    unchecked_calls = sum(
        passes for index, passes in enumerate(layer_passes) if not is_checkpointed(index, every_n_layers)
    )
    extra = unchecked_calls * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def kept_bytes(
    step: StepMemory, layer_passes: Sequence[int], kept_bytes_per_token: Sequence[int], every_n_layers: int
) -> int:
    """What the first-pass keeps hold over a forward under ``every_n_layers``: each checkpointed call keeps its bytes
    per token for every token of the micro-batch until its layer's backward, so all of them at the head phase. Added
    to every phase of :func:`predict_peak`, as the backward starts with all of them held."""
    if not kept_bytes_per_token:
        return 0
    per_token = sum(
        passes * per_call
        for index, (passes, per_call) in enumerate(zip(layer_passes, kept_bytes_per_token, strict=True))
        if is_checkpointed(index, every_n_layers)
    )
    return per_token * step.layer_input_tokens


@dataclass(frozen=True)
class PlanChoice:
    every_n_layers: int
    keeps_first_pass: bool
    predicted_peak: int


def resolve_plan(
    step: StepMemory,
    layer_passes: Sequence[int],
    budget_bytes: int,
    floor_index: int = 0,
    kept_bytes_per_token: Sequence[int] = (),
    keep_allowed: bool = True,
) -> PlanChoice:
    """:func:`resolve_policy`'s policy, with the first-pass keeps on where its prediction with them fits too. The keeps
    never move the policy: they ride on the one the budget picks without them, and stay off where they would not fit,
    full checkpointing over budget above all."""
    every_n, predicted = resolve_policy(step, layer_passes, budget_bytes, floor_index)
    if keep_allowed and any(kept_bytes_per_token) and every_n != CHECKPOINTING_OFF:
        with_keep = predicted + kept_bytes(step, layer_passes, kept_bytes_per_token, every_n)
        if with_keep <= budget_bytes:
            return PlanChoice(every_n, True, with_keep)
    return PlanChoice(every_n, False, predicted)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def is_largest_micro_batch(step: StepMemory, ctx: PlanContext) -> bool:
    """Whether the measured step bounds every later one: packed rows fill each micro-batch, and unpacked rows only
    when the step's micro-batch carried ``per_device_train_batch_size`` × ``max_length`` tokens."""
    return ctx.packed_rows or (
        ctx.plans_unpacked_rows
        and ctx.micro_batch_tokens is not None
        and step.layer_input_tokens >= ctx.micro_batch_tokens
    )


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory, layer_passes: Sequence[int], budget_bytes: int, floor_index: int = 0
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(len(layer_passes))[floor_index:]:
        predicted = predict_peak(step, layer_passes, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = is_checkpointed(index, every_n_layers)
    return sum(layer.gradient_checkpointing for layer in layers)
