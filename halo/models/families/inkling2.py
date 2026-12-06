"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions on one fused
kernel whose taps stop at the start of each packed document, the block and message attention residuals on another,
the per-head clips and norms of the attention projections on a third, and Mini's message gates around their matmuls
on a fourth."""

from __future__ import annotations

import functools
import itertools
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.attention_residual import (
    attention_residual,
    uses_attention_residual_kernel,
    warm_attention_residual_kernels,
)
from halo.kernels.head_norm import HeadNorm, uses_head_norm_kernel, warm_head_norm_kernels
from halo.kernels.message_gate import (
    message_gate_input,
    message_gate_output,
    uses_message_gate_kernel,
    warm_message_gate_kernels,
)
from halo.kernels.short_convolution import (
    dynamic_short_convolution,
    short_convolution,
    uses_short_convolution_kernel,
    warm_short_convolution_kernels,
)
from halo.log import warn_once
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# The state dtypes the residual kernel is warmed for, finished blocks and partial block alike.
_RESIDUAL_KERNEL_DTYPES = (torch.bfloat16, torch.float32)
# The reason of a call with the knob off, off CUDA or empty: expected, so never logged.
_EXPECTED_RESIDUAL_FALLBACK = "the knob off, off CUDA or empty"

_warned_residual_fallbacks: set[str] = set()
# The state and scale dtypes the head-norm kernel runs on, each warmed at load.
_HEAD_NORM_DTYPES = (torch.bfloat16, torch.float32)
# The reason of a call with the knob off, off CUDA or empty: expected, so never logged.
_EXPECTED_HEAD_NORM_FALLBACK = "the knob off, off CUDA or empty"
# Each family's copy of a class, Inkling 2's then Inkling-2-Mini's.
_L2_CLIPS = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIPS = (inkling2_modeling.Inkling2ScaledL2Clip, inkling2_loop_modeling.Inkling2LoopScaledL2Clip)
_LOG_SCALED_L2_CLIPS = (inkling2_modeling.Inkling2LogScaledL2Clip, inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip)
_RMS_NORMS = (inkling2_modeling.Inkling2UnweightedRMSNorm, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm)
_PROJECTIONS = (
    inkling2_modeling.Inkling2QueryProjection,
    inkling2_modeling.Inkling2KeyValueProjection,
    inkling2_loop_modeling.Inkling2LoopQueryProjection,
    inkling2_loop_modeling.Inkling2LoopKeyValueProjection,
)
_RELATIVE_POSITION_BIASES = (
    inkling2_modeling.Inkling2RelativePositionBias,
    inkling2_loop_modeling.Inkling2LoopRelativePositionBias,
)

_warned_head_norm_fallbacks: set[str] = set()
# Set on the forward's 2D padding mask: the fp32 copy the convolution kernel reads.
_KERNEL_MASK_ATTR = "_inkling2_kernel_mask"
# The input dtypes the convolution kernel is warmed for and runs on.
_CONVOLUTION_KERNEL_DTYPES = (torch.bfloat16, torch.float32)
# The reason of a call with the knob off, off CUDA, under a KV cache or with upstream's ``seq_idx``: never logged.
_EXPECTED_CONVOLUTION_FALLBACK = "the knob off, off CUDA, a KV cache or seq_idx"

_warned_convolution_fallbacks: set[str] = set()
# The hidden state, message and projection dtypes the message-gate kernels are warmed for and run on.
_MESSAGE_GATE_KERNEL_DTYPES = (torch.bfloat16, torch.float32)
# The reason of a call with the knob off, off CUDA or empty: expected, so never logged.
_EXPECTED_MESSAGE_GATE_FALLBACK = "the knob off, off CUDA or empty"

_warned_message_gate_fallbacks: set[str] = set()


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _residual_fallback(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor
) -> str | None:
    """Why this call runs the eager residual, or None for the kernel."""
    if not uses_attention_residual_kernel() or not partial_block_states.is_cuda or partial_block_states.numel() == 0:
        return _EXPECTED_RESIDUAL_FALLBACK
    if queries.requires_grad:
        return "trainable queries, whose gradient the kernel does not compute"
    dtypes = (block_states.dtype, partial_block_states.dtype)
    if any(dtype not in _RESIDUAL_KERNEL_DTYPES for dtype in dtypes):
        return f"block states in {dtypes[0]} and a partial block in {dtypes[1]} (bf16 or fp32 each)"
    return None


def _attention_residual(module, block_states, partial_block_states, queries):
    """``[..., queries, hidden]`` in fp32: ``queries`` attend over the RMS-normed block states and partial block,
    on :func:`attention_residual` where it runs, else as upstream's eager attention computes it: two matmuls and a
    softmax over the blocks, never SDPA, whose backward holds a gradient tile of a whole query block per position."""
    reason = _residual_fallback(block_states, partial_block_states, queries)
    if reason is None:
        return attention_residual(block_states, partial_block_states, queries, module.norm.eps)
    if reason != _EXPECTED_RESIDUAL_FALLBACK and is_global_main_process():
        warn_once(
            logger, _warned_residual_fallbacks, reason, "Inkling 2's attention residuals run eagerly on %s.", reason
        )
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = module.norm(stacked_states)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * stacked_states.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states (:func:`_attention_residual`)."""
    queries = self.query.float().view(-1, partial_block_states.shape[-1])
    return _attention_residual(self, block_states, partial_block_states, queries).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


# Set by the looped decoder layer's forward on its q, k and v message gates for one layer call. A sliding looped layer
# hands the three one hidden state, so the first gate's norm of it serves the other two; a full looped layer hands each
# its own, and each takes its own norm.
_SHARED_HIDDEN_NORM_ATTR = "_inkling2_shared_hidden_norm"
_QKV_MESSAGE_GATES = ("q_message_gate", "k_message_gate", "v_message_gate")


def _is_plain_linear(linear: nn.Module) -> bool:
    """A bias-free ``nn.Linear`` that nothing wraps: no FSDP2 or PEFT subclass, no hooks, a plain weight tensor. Its
    weight can join another's in one matmul without skipping anything its own call would run."""
    return (
        type(linear) is nn.Linear
        and linear.bias is None
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
        and type(linear.weight) in (nn.Parameter, torch.Tensor)
    )


def _gate_hidden_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``self.norm`` of the fp32 hidden state, or the norm another gate of the same layer call already took of it. The
    shared norm is dropped once the last gate sharing it has read it, so it lives no longer than one gate's would."""
    shared = getattr(self, _SHARED_HIDDEN_NORM_ATTR, None)
    if shared is None:
        return self.norm(hidden_states.float())
    eps = getattr(self.norm, "eps", None)
    if shared.get("input") is hidden_states and shared.get("eps") == eps and "normed" in shared:
        normed = shared["normed"]
    else:
        normed = self.norm(hidden_states.float())
        shared.update(input=hidden_states, eps=eps, normed=normed)
    shared["left"] -= 1
    if shared["left"] <= 0:
        shared.pop("input", None)
        shared.pop("normed", None)
    return normed


def _gate_activations(self, gate_hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``tanh`` of the forget and message projections. The two read the same input, so where both are plain linears
    at one dtype they run as one matmul and one ``tanh``; otherwise each runs through its own call."""
    forget, message = self.forget_gate_proj, self.message_gate_proj
    weight = _plain_gate_weight(self)
    if weight is not None:
        both = F.linear(gate_hidden_states.to(weight.dtype), weight).float().tanh()
        return both.split([forget.out_features, message.out_features], dim=-1)
    return (
        torch.tanh(_gate_projection(forget, gate_hidden_states)),
        torch.tanh(_gate_projection(message, gate_hidden_states)),
    )


def _plain_gate_weight(self) -> torch.Tensor | None:
    """The forget and message projections' weights as one, where both are plain linears at one dtype, else None."""
    forget, message = self.forget_gate_proj, self.message_gate_proj
    if _is_plain_linear(forget) and _is_plain_linear(message) and forget.weight.dtype == message.weight.dtype:
        return torch.cat([forget.weight, message.weight])
    return None


def _message_gate_fallback(self, hidden_states: torch.Tensor, message: torch.Tensor) -> str | None:
    """Why this call runs the eager gate, or None for the kernels."""
    if not uses_message_gate_kernel() or not hidden_states.is_cuda or hidden_states.numel() == 0:
        return _EXPECTED_MESSAGE_GATE_FALLBACK
    if not isinstance(self.norm, _RMS_NORMS):
        return f"a {type(self.norm).__name__} norm, which the kernel does not compute"
    if hidden_states.shape != message.shape:
        return "a message whose shape differs from the hidden state's"
    dtypes = (hidden_states.dtype, message.dtype, self.down_proj.weight.dtype)
    if any(dtype not in _MESSAGE_GATE_KERNEL_DTYPES for dtype in dtypes):
        return f"a hidden state in {dtypes[0]}, a message in {dtypes[1]} and down_proj in {dtypes[2]} (bf16 or fp32)"
    return None


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. On CUDA the norms run as one kernel and,
    where both projections are plain linears, ``tanh`` and the combine as another (:mod:`halo.kernels.message_gate`);
    ``down_proj`` always runs through its own call."""
    reason = _message_gate_fallback(self, hidden_states, message)
    if reason is None:
        gate_input = message_gate_input(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_input)
        weight = _plain_gate_weight(self)
        if weight is not None and weight.dtype in _MESSAGE_GATE_KERNEL_DTYPES:
            preact = F.linear(gate_hidden_states.to(weight.dtype), weight)
            return message_gate_output(preact, hidden_states, message)
        if weight is not None and is_global_main_process():
            reason = f"gate projections in {weight.dtype} (bf16 or fp32)"
            warn_once(
                logger,
                _warned_message_gate_fallbacks,
                reason,
                "Inkling-2-Mini's message gates run tanh and the combine eagerly on %s.",
                reason,
            )
        forget_gate, message_gate = _gate_activations(self, gate_hidden_states.float())
        return (1 - forget_gate) * hidden_states.float() + message_gate * message.float()
    if reason != _EXPECTED_MESSAGE_GATE_FALLBACK and is_global_main_process():
        warn_once(
            logger, _warned_message_gate_fallbacks, reason, "Inkling-2-Mini's message gates run eagerly on %s.", reason
        )
    normed_hidden = _gate_hidden_norm(self, hidden_states)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([normed_hidden, self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate, message_gate = _gate_activations(self, gate_hidden_states)
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    return _attention_residual(self, block_states, partial_block_states, self.query[loop_layer_idx].float())


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _find_head_norm(norm: nn.Module) -> tuple[HeadNorm, torch.Tensor | None] | None:
    """The kernel's norm and the scale computing ``norm``'s forward, or None for a module it does not compute."""
    if isinstance(norm, _LOG_SCALED_L2_CLIPS):
        log_scale = norm.log_scale
        head_norm = HeadNorm.l2_clip(
            norm.l2_clip.threshold, log_scale.log_scaling_alpha, log_scale.log_scaling_n_floor
        )
        return head_norm, norm.scale
    if isinstance(norm, _SCALED_L2_CLIPS):
        return HeadNorm.l2_clip(norm.threshold), norm.scale
    if isinstance(norm, _L2_CLIPS):
        return HeadNorm.l2_clip(norm.threshold), None
    if isinstance(norm, _RMS_NORMS):
        return HeadNorm.rms(norm.eps), None
    return None


def _head_norm_fallback(
    resolved: tuple[HeadNorm, torch.Tensor | None] | None, states: torch.Tensor, position_ids: torch.Tensor | None
) -> str | None:
    """Why this call runs the norm module eagerly, or None for the kernel."""
    if not uses_head_norm_kernel() or not states.is_cuda or states.numel() == 0:
        return _EXPECTED_HEAD_NORM_FALLBACK
    if resolved is None:
        return "a norm module the kernel does not compute"
    head_norm, scale = resolved
    if scale is not None and scale.requires_grad:
        return "a trainable scale, whose gradient the kernel does not compute"
    if states.dim() != 4 or states.dtype not in _HEAD_NORM_DTYPES:
        return f"{states.dtype} states of {states.dim()} dimensions (bf16 or fp32, [batch, seq, heads, width])"
    if scale is not None and scale.dtype not in _HEAD_NORM_DTYPES:
        return f"a {scale.dtype} scale (bf16 or fp32)"
    if head_norm.log_alpha is not None and (position_ids.dim() != 2 or position_ids.dtype != torch.long):
        return f"{position_ids.dtype} position_ids of {position_ids.dim()} dimensions (int64, [batch, seq])"
    return None


def _head_norm(
    norm: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None = None, *, heads_major: bool = False
) -> torch.Tensor:
    """``norm(states[, position_ids])`` on the fused kernel where it runs, laid out ``[batch, heads, seq, width]``
    under ``heads_major``, else on the module."""
    resolved = _find_head_norm(norm)
    reason = _head_norm_fallback(resolved, states, position_ids)
    if reason is None:
        head_norm, scale = resolved
        positions = None if head_norm.log_alpha is None else position_ids
        return head_norm(states, scale, positions, heads_major=heads_major)
    if reason != _EXPECTED_HEAD_NORM_FALLBACK and is_global_main_process():
        warn_once(
            logger, _warned_head_norm_fallbacks, reason, "Inkling 2's attention head norms run eagerly on %s.", reason
        )
    return norm(states) if position_ids is None else norm(states, position_ids)


def _query_projection_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Upstream's, the clip on :func:`_head_norm` and written heads-major, as the attention reads it."""
    states = self.linear(hidden_states)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return _head_norm(self.norm, states, position_ids, heads_major=True).transpose(1, 2)


@takes_legacy_cache_names
def _key_value_projection_forward(self, hidden_states, cache=None, conv_mask=None, cache_offset=0, **kwargs):
    """Upstream's, the key's clip or the value's norm on :func:`_head_norm` and written heads-major."""
    states = self.linear(hidden_states)
    states = self.sconv(states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return _head_norm(self.norm, states, heads_major=True).transpose(1, 2)


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = _head_norm(self.norm, relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        # A looped layer's q, k and v gates share one norm of the hidden state, for this call only.
        gates = [gate for name in _QKV_MESSAGE_GATES if (gate := getattr(self, name, None)) is not None]
        shared_norm = {"left": len(gates)}
        for gate in gates:
            setattr(gate, _SHARED_HIDDEN_NORM_ATTR, shared_norm)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
            for gate in gates:
                setattr(gate, _SHARED_HIDDEN_NORM_ATTR, None)
            shared_norm.clear()

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _convolution_fallback(hidden_states, cache, kwargs, *dtypes: torch.dtype) -> str | None:
    """Why this call runs the eager convolution, or None for the kernel. ``dtypes`` are those of its other inputs."""
    if not uses_short_convolution_kernel() or not hidden_states.is_cuda or cache is not None:
        return _EXPECTED_CONVOLUTION_FALLBACK
    if kwargs.get("seq_idx") is not None:
        return _EXPECTED_CONVOLUTION_FALLBACK
    if any(dtype not in _CONVOLUTION_KERNEL_DTYPES for dtype in (hidden_states.dtype, *dtypes)):
        return f"inputs in {(hidden_states.dtype, *dtypes)} (bf16 or fp32 each)"
    return None


def _uses_convolution_kernel(hidden_states, cache, kwargs, *dtypes: torch.dtype) -> bool:
    reason = _convolution_fallback(hidden_states, cache, kwargs, *dtypes)
    if reason is not None and reason != _EXPECTED_CONVOLUTION_FALLBACK and is_global_main_process():
        warn_once(
            logger, _warned_convolution_fallbacks, reason, "Inkling 2's short convolutions run eagerly on %s.", reason
        )
    return reason is None


def _kernel_mask(conv_mask: torch.Tensor | None) -> torch.Tensor | None:
    """The forward's ``[batch, seq]`` padding mask in fp32, converted once per forward for every layer."""
    if conv_mask is None:
        return None
    mask = getattr(conv_mask, _KERNEL_MASK_ATTR, None)
    if mask is None:
        mask = conv_mask.to(torch.float32).contiguous()
        setattr(conv_mask, _KERNEL_MASK_ATTR, mask)
    return mask


def _kernel_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The one row's document positions the kernel stops each tap at, or None on rows holding one document each."""
    if not _layer_crossing_taps(convolution, hidden_states):
        return None
    return convolution.document_positions[0].long()


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        weight = self.conv1d.weight
        if self.conv1d.bias is None and _uses_convolution_kernel(hidden_states, cache, kwargs, weight.dtype):
            positions = _kernel_positions(self, hidden_states)
            return short_convolution(hidden_states, weight.squeeze(1).float(), _kernel_mask(conv_mask), positions)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        static_weight = self.static_weight
        if _uses_convolution_kernel(hidden_states, cache, kwargs, static_weight.dtype, self.weight_proj.weight.dtype):
            positions = _kernel_positions(self, hidden_states)
            dynamic_weights = self.weight_proj(dynamic_input)
            return dynamic_short_convolution(
                hidden_states,
                dynamic_weights,
                static_weight.float(),
                self.num_heads,
                _kernel_mask(conv_mask),
                positions,
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_KEY_VALUE_PROJECTION_PARAMETERS = ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("QueryProjection").forward, ("self", "hidden_states", "position_ids"), "_query_projection_forward"
    )
    verify_upstream_parameters(
        cls("KeyValueProjection").forward, _KEY_VALUE_PROJECTION_PARAMETERS, "_key_value_projection_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("QueryProjection"), _query_projection_forward)
    patch_layer_forward(cls("KeyValueProjection"), _key_value_projection_forward)
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def attention_residual_layouts(model: nn.Module) -> set[tuple[int, int, float]]:
    """``(hidden size, query count, norm eps)`` of each block and message attention residual of ``model``."""
    block_residuals = (
        inkling2_modeling.Inkling2BlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    )
    layouts = set()
    for module in model.modules():
        if isinstance(module, block_residuals):
            hidden = module.query.shape[-1]
            layouts.add((hidden, module.query.numel() // hidden, module.norm.eps))
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
            layouts.add((module.query.shape[-1], module.query.shape[-2], module.norm.eps))
    return layouts


def warm_inkling2_attention_residuals(model: nn.Module) -> None:
    """Compile the residual kernel's forward and backward for each layout of ``model`` on the current CUDA device, over
    bf16 or fp32 block states and partial block, so no step compiles one. Rank-local; a no-op with the knob off or no
    CUDA."""
    if not uses_attention_residual_kernel() or not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    for hidden, n_queries, eps in sorted(attention_residual_layouts(model)):
        for block_dtype in _RESIDUAL_KERNEL_DTYPES:
            for partial_dtype in _RESIDUAL_KERNEL_DTYPES:
                warm_attention_residual_kernels(device, hidden, n_queries, block_dtype, partial_dtype, eps)


def message_gate_layouts(model: nn.Module) -> set[tuple[int, float]]:
    """``(hidden size, norm eps)`` of each message gate of ``model`` whose norm the kernel computes."""
    return {
        (module.forget_gate_proj.out_features, module.norm.eps)
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate) and isinstance(module.norm, _RMS_NORMS)
    }


def warm_inkling2_message_gates(model: nn.Module) -> None:
    """Compile the message-gate kernels' forward and backward for each layout of ``model`` on the current CUDA device,
    over bf16 or fp32 hidden states, messages and projections, so no step compiles one. Rank-local; a no-op with the
    knob off or no CUDA."""
    if not uses_message_gate_kernel() or not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    dtypes = _MESSAGE_GATE_KERNEL_DTYPES
    for hidden, eps in sorted(message_gate_layouts(model)):
        for hidden_dtype, message_dtype, projection_dtype in itertools.product(dtypes, dtypes, dtypes):
            warm_message_gate_kernels(device, hidden, hidden_dtype, message_dtype, projection_dtype, eps)


def head_norm_layouts(model: nn.Module) -> set[tuple[HeadNorm, int, bool]]:
    """``(norm, width, scaled)`` of each attention projection's and relative-logits' head norm of ``model`` that the
    kernel computes."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, _PROJECTIONS):
            width = module.head_dim
        elif isinstance(module, _RELATIVE_POSITION_BIASES):
            width = module.proj.shape[0]
        else:
            continue
        resolved = _find_head_norm(module.norm)
        if resolved is not None:
            layouts.add((resolved[0], width, resolved[1] is not None))
    return layouts


def warm_inkling2_head_norms(model: nn.Module) -> None:
    """Compile the head-norm kernel's forward and backward for each layout of ``model`` on the current CUDA device,
    over bf16 or fp32 states and scale, so no step compiles one. Rank-local; a no-op with the knob off or no CUDA."""
    if not uses_head_norm_kernel() or not torch.cuda.is_available():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    for head_norm, width, scaled in sorted(head_norm_layouts(model), key=str):
        for dtype in _HEAD_NORM_DTYPES:
            for scale_dtype in _HEAD_NORM_DTYPES if scaled else (None,):
                # The head count is a runtime argument: one head compiles what every layer runs.
                warm_head_norm_kernels(device, head_norm, 1, width, dtype, scale_dtype)


def short_convolution_layouts(model: nn.Module) -> set[tuple[int, int, int | None]]:
    """``(channels, kernel size, heads)`` of each short convolution of ``model``, heads None on a static one."""
    static = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
    dynamic = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    layouts = set()
    for module in model.modules():
        if isinstance(module, static):
            layouts.add((module.conv1d.in_channels, module.conv_kernel_size, None))
        elif isinstance(module, dynamic):
            layouts.add((module.static_weight.shape[-1], module.conv_kernel_size, module.num_heads))
    return layouts


def warm_inkling2_short_convolutions(model: nn.Module, device: torch.device | None = None) -> None:
    """Compile the convolution kernels for each layout of ``model`` on ``device`` (the current CUDA device by default),
    over bf16 or fp32 inputs and per-token weights, so no step compiles one. Rank-local; a no-op with the knob off, or
    with no device given and no CUDA."""
    if not uses_short_convolution_kernel():
        return
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    for channels, kernel_size, num_heads in sorted(short_convolution_layouts(model), key=str):
        for dtype in _CONVOLUTION_KERNEL_DTYPES:
            if num_heads is None:
                warm_short_convolution_kernels(device, channels, kernel_size, dtype)
                continue
            for dynamic_dtype in _CONVOLUTION_KERNEL_DTYPES:
                warm_short_convolution_kernels(
                    device, channels, kernel_size, dtype, num_heads=num_heads, dynamic_dtype=dynamic_dtype
                )


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(warm_inkling2_attention_residuals)
    register_kernel_warmup(warm_inkling2_head_norms)
    register_kernel_warmup(warm_inkling2_short_convolutions)
    register_kernel_warmup(warm_inkling2_message_gates)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
