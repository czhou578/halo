"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per batch and forward.
A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import itertools
import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.models.gradient_checkpointing import (
    FirstPassKeep,
    RecomputeScope,
    active_recompute_scope,
    get_first_pass_keeps,
    register_first_pass_keep,
    unregister_first_pass_keep,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# Off by default. On, a layer under reentrant gradient checkpointing keeps each attention call's output and LSE from
# its first forward, and its recompute replays them instead of running the attention forward again.
SAVE_ATTENTION_UNDER_CHECKPOINT_ENV = "HALO_SAVE_ATTENTION_UNDER_CHECKPOINT"
# The keep's name among the first-pass keeps the gradient-checkpointing plan turns on or off.
ATTENTION_KEEP = "inkling2_relative_flex_attention"
# A call's slot in its checkpoint's recompute scope, and the key of what the first pass keeps there.
_REPLAY_SLOT = "inkling2_relative_flex_replay"
_KEPT = "kept"
# The LSE's bytes per head and token, beside the output's head_dim at the run dtype.
_LSE_BYTES = 4

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so a row is more than one tile: a shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none) and batch class (one row or several), so it compiles four graphs per signature: at
# warm-up on two or more ranks, at first use on one, where the load skips the fenced warm-up. Dynamic, so each
# micro-batch's length and batch size reuse them.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _batch_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are contiguous int32 ``[batch, seq]``. One mask function for every call, so the window
    and an absent padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured,
    the fp32 kernel's products round to about 1e-3 on a row of several tiles."""
    batch, length = first.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=batch, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """The batch's mask over ``max(length, _MIN_ROW_LENGTH)`` tokens a row: a padding token past ``length`` reaches
    itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    block_mask = _batch_block_mask(first.contiguous(), valid.contiguous())
    cache[key] = (padding_mask, block_mask)
    return block_mask


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _flex(query, key, value, position_bias, block_mask: BlockMask, scaling: float):
    """The compiled kernel's output and LSE over the padded rows, in the caller's grad mode."""
    with torch.autocast(query.device.type, enabled=False):
        out, aux = _compiled_flex(
            query,
            key,
            value,
            score_mod=_relative_score_mod(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
        )
    return out, aux.lse


def is_attention_saved_under_checkpoint() -> bool:
    return env_flag(SAVE_ATTENTION_UNDER_CHECKPOINT_ENV, False)


class _KeepState:
    """The keep's run-time switch, which the gradient-checkpointing plan sets, and the notes it logs once a
    process."""

    enabled = False
    logged: set[str] = set()


def _set_keeps_attention(enabled: bool) -> None:
    _KeepState.enabled = enabled


def _log_once(key: str, message: str, level: int = logging.INFO) -> None:
    """Notes ``key`` on every rank, so each rank's checks can read it, and logs its line once on global rank 0."""
    if key not in _KeepState.logged:
        _KeepState.logged.add(key)
        if is_global_main_process():
            logger.log(level, f"{SAVE_ATTENTION_UNDER_CHECKPOINT_ENV}: {message}")


def _kept_bytes_per_token(layer: torch.nn.Module) -> int:
    """What one call of ``layer`` keeps per token: its output at the run dtype and its fp32 LSE, per head. 0 for a
    layer whose attention is not ``inkling2_relative_flex``'s."""
    attention = getattr(layer, "self_attn", None)
    if (
        not isinstance(attention, _ATTENTION_CLASSES)
        or attention.config._attn_implementation != INKLING2_RELATIVE_FLEX
    ):
        return 0
    params = list(attention.parameters())
    # A frozen base weight carries the run dtype where an adapter's may be wider.
    dtype = next((p.dtype for p in params if not p.requires_grad), params[0].dtype if params else torch.bfloat16)
    return attention.num_heads * (attention.head_dim * dtype.itemsize + _LSE_BYTES)


_ATTENTION_FIRST_PASS_KEEP = FirstPassKeep(ATTENTION_KEEP, _kept_bytes_per_token, _set_keeps_attention)


def _replay_slot(module) -> tuple[RecomputeScope | None, dict | None]:
    """The call's slot in its checkpoint's recompute scope: a training call of a checkpointed layer with the keep on.
    Both passes take it, so the recompute reads the slot its first pass filled."""
    if module is None or not _KeepState.enabled:
        return None, None
    scope = active_recompute_scope()
    if scope is None:
        if torch.is_grad_enabled() and getattr(module, "training", False):
            _log_once(
                "unscoped",
                "an attention call trained outside a scoped checkpoint (a layer the plan leaves unchecked, or a "
                "checkpoint Halo did not scope), so it keeps nothing.",
            )
        return None, None
    if not scope.grad_enabled:
        return None, None
    return scope, scope.slot(module, _REPLAY_SLOT)


def _layout(tensor: torch.Tensor) -> tuple:
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.dtype,
        tensor.device,
    )


class _DeferredInputs:
    """The kernel graph's saved inputs, packed as their index in the first pass, where nothing else keeps them, and
    unpacked as the recompute's tensors of the same values and layout. So a kept call holds its output and LSE (and
    the block mask's small tensors), not its query, key, value or relative logits. Saved-tensor hooks skip autograd's
    version check, so the recompute's tensors' versions are recorded when bound and checked when unpacked."""

    __slots__ = ("_inputs", "_layouts", "_versions", "aliased", "bound")

    def __init__(self, inputs: tuple[torch.Tensor, ...]):
        self._inputs: tuple[torch.Tensor, ...] | None = inputs
        self._layouts = tuple(_layout(t) for t in inputs)
        self._versions: tuple[int, ...] = ()
        self.aliased = False
        self.bound: tuple[torch.Tensor, ...] | None = None

    def bind(self, tensors: tuple[torch.Tensor, ...]) -> None:
        self.bound = tensors
        self._versions = tuple(t._version for t in tensors)

    def release(self) -> None:
        self.bound = None

    def pack(self, tensor: torch.Tensor):
        for index, (inp, layout) in enumerate(zip(self._inputs, self._layouts, strict=True)):
            if tensor is inp or _layout(tensor) == layout:
                return index
        if any(tensor.untyped_storage().data_ptr() == layout[0] for layout in self._layouts):
            self.aliased = True  # a view of an input the index cannot stand for
        return tensor

    def unpack(self, packed):
        if not isinstance(packed, int):
            return packed
        if self.bound is None:
            raise RuntimeError(
                f"{INKLING2_RELATIVE_FLEX}: a kept attention call's backward ran before its checkpoint recompute bound "
                "the recomputed inputs."
            )
        tensor = self.bound[packed]
        if tensor._version != self._versions[packed]:
            raise RuntimeError(
                f"{INKLING2_RELATIVE_FLEX}: the recompute's attention input {packed} (query, key, value, relative "
                f"logits) was modified in place between its forward and its backward (version "
                f"{self._versions[packed]} -> {tensor._version}), which the kept call's backward reads. Set "
                f"{SAVE_ATTENTION_UNDER_CHECKPOINT_ENV}=0 or stop the in-place write."
            )
        if _layout(tensor)[1:] != self._layouts[packed][1:]:
            raise RuntimeError(
                f"{INKLING2_RELATIVE_FLEX}: the recompute's attention input {packed} has layout {_layout(tensor)[1:]}, "
                f"the first pass's {self._layouts[packed][1:]}."
            )
        return tensor

    def seal(self) -> None:
        """After the first pass's call: drop the references to its inputs, so their memory goes with the layer's."""
        self._inputs = None


class _Roots(torch.autograd.Function):
    """A fresh tensor on its input's storage, joined to a scalar leaf, so no AccumulateGrad node keeps its memory
    alive, as a detached leaf's would."""

    @staticmethod
    def forward(ctx, anchor, tensor):
        return tensor.new_empty(0).set_(
            tensor.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride()
        )

    @staticmethod
    def backward(ctx, grad):
        return None, grad


def _graph_roots(anchor: torch.Tensor, inputs) -> tuple[torch.Tensor, ...]:
    """The kernel graph's inputs, laid out as the recompute hands them over: a view (the relative logits, transposed)
    stays a view of a root on its base, as the compiled graphs guard on it. Each input has a root node of its own, so
    reading one input's gradient at its edge runs no other input's view backward."""
    roots = []
    for t in inputs:
        if t._base is None:
            roots.append(_Roots.apply(anchor, t))
        else:
            roots.append(_Roots.apply(anchor, t._base).as_strided(t.shape, t.stride(), t.storage_offset()))
    return tuple(roots)


class _KeptCall(NamedTuple):
    out: torch.Tensor
    lse: torch.Tensor
    edges: tuple
    deferred: _DeferredInputs


def _first_pass_kept_for_replay(slot: dict, inputs, block_mask: BlockMask, scaling: float):
    """The first, no-grad pass of a reentrant checkpoint: run the training graph, whose saved output and LSE the slot
    keeps for the recompute. Its inputs are packed out of the graph."""
    anchor = torch.zeros((), device=inputs[0].device, requires_grad=True)
    with torch.enable_grad():
        roots = _graph_roots(anchor, inputs)
        deferred = _DeferredInputs(roots)
        with torch.autograd.graph.saved_tensors_hooks(deferred.pack, deferred.unpack):
            out, lse = _flex(*roots, block_mask, scaling)
    deferred.seal()
    if deferred.aliased:
        _log_once(
            "aliased",
            "the attention graph saved a view of one of its inputs that the kept call cannot hand back from the "
            "recompute, so nothing is kept: the recompute runs the attention forward again, as with the switch off.",
            logging.WARNING,
        )
    else:
        edges = tuple(torch.autograd.graph.get_gradient_edge(root) for root in roots)
        slot[_KEPT] = _KeptCall(out, lse, edges, deferred)
    return out.detach(), lse.detach()


class _ReplayedFlexAttention(torch.autograd.Function):
    """The recompute's attention: the first pass's output and LSE, and FlexAttention's backward over the first pass's
    graph, its saved inputs unpacked as the recomputed ones. The kept tensors go with the backward."""

    @staticmethod
    def forward(ctx, kept: _KeptCall, query, key, value, position_bias):
        kept.deferred.bind((query, key, value, position_bias))
        ctx.kept = kept
        return kept.out.detach(), kept.lse.detach()

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        kept, ctx.kept = ctx.kept, None
        if kept is None:
            raise RuntimeError(
                f"{INKLING2_RELATIVE_FLEX}: a kept attention call's backward ran twice (a backward through a graph "
                f"kept with retain_graph=True); its kept tensors went with the first. Set "
                f"{SAVE_ATTENTION_UNDER_CHECKPOINT_ENV}=0 to backward twice."
            )
        try:
            grads = torch.autograd.grad(
                (kept.out, kept.lse), kept.edges, (grad_out.to(kept.out.dtype), grad_lse), allow_unused=True
            )
        finally:
            kept.deferred.release()
        return (None, *grads)


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    block_mask = _block_mask(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    inputs = (query, key, value, position_bias)
    scope, slot = _replay_slot(module)
    if slot is not None and not scope.is_recompute and not torch.is_grad_enabled():
        out, lse = _first_pass_kept_for_replay(slot, inputs, block_mask, scaling)
    elif slot is not None and scope.is_recompute and torch.is_grad_enabled() and _KEPT in slot:
        out, lse = _ReplayedFlexAttention.apply(slot.pop(_KEPT), *inputs)
    else:
        if slot is not None and not scope.is_recompute:
            _log_once(
                "non-reentrant",
                "a non-reentrant checkpoint records the attention graph in its first pass, so nothing is kept.",
            )
        records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in inputs)
        if records_grad:
            # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
            inputs = tuple(t if t.requires_grad else t.detach().requires_grad_() for t in inputs)
        with torch.set_grad_enabled(records_grad):
            out, lse = _flex(*inputs, block_mask, scaling)
    out = out[:, :, :length]
    lse = lse[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    """Also registers the attention keep when ``HALO_SAVE_ATTENTION_UNDER_CHECKPOINT`` is on, switched on at its first
    registration and left as the gradient-checkpointing plan sets it after that, and unregisters it when off."""
    if is_attention_saved_under_checkpoint():
        if ATTENTION_KEEP not in {keep.name for keep in get_first_pass_keeps()}:
            register_first_pass_keep(_ATTENTION_FIRST_PASS_KEEP)
            _set_keeps_attention(True)
    else:
        unregister_first_pass_keep(ATTENTION_KEEP)
        _set_keeps_attention(False)
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _warmup_batches(call: _WarmupCall, seq: int) -> tuple[int, int]:
    """One row and several: the batch axis specializes at 1 as the length does, so they are two graphs. The several is
    a size no other warm-up axis holds, which duck sizing would otherwise tie the batch to."""
    taken = {call.heads, call.kv_heads, call.head_dim, call.extent, seq}
    return 1, next(batch for batch in itertools.count(2) if batch not in taken)


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graphs and, per attention signature of the model, the training and forward-only graphs,
    each at one batch row and at several, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for batch, records_grad in itertools.product(_warmup_batches(call, seq), (True, False)):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(batch, call.heads, seq, call.head_dim),
                zeros(batch, call.kv_heads, seq, call.head_dim),
                zeros(batch, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                sinks=zeros(batch, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only, one batch row and several)"
    )
