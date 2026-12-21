"""Autoregressive, beam, and speculative transformer decoding."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from foreblocks.nn.attention.cache.base import map_cache_state
from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.cache.paged import PagedKVCache
from foreblocks.nn.transformer.config import GenerationConfig
from foreblocks.nn.transformer.runtime.cache import DecoderCacheManager
from foreblocks.nn.transformer.runtime.contracts import DecoderOwner
from foreblocks.nn.transformer.runtime.outputs import TransformerGenerationOutput
from foreblocks.nn.transformer.runtime.state import DecoderState


@torch.no_grad()
def beam_search(
    decoder: DecoderOwner,
    cache_manager: DecoderCacheManager,
    initial_tgt: torch.Tensor,
    memory: torch.Tensor,
    max_new_tokens: int,
    num_beams: int,
    proposal_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, DecoderState]:
    if num_beams < 1 or max_new_tokens < 1:
        raise ValueError("num_beams and max_new_tokens must be positive")
    batch_size = initial_tgt.size(0)
    prediction, state = decoder.forward_one_step(initial_tgt, memory)
    prediction = prediction[:, -1:, :]
    score_dtype = torch.promote_types(prediction.dtype, torch.float32)
    beam_scores = prediction.new_zeros(batch_size, 1, dtype=score_dtype)
    ancestry = []
    batch_rows = torch.arange(batch_size, device=prediction.device)
    beam_memory = memory
    for step in range(max_new_tokens):
        candidates, candidate_scores = proposal_fn(prediction, step)
        if candidates.ndim != 3 or candidate_scores.shape != candidates.shape[:2]:
            raise ValueError("proposal_fn must return [N,K,C] values and [N,K] scores")
        current_beams, choices = beam_scores.size(1), candidates.size(1)
        if candidates.size(0) != batch_size * current_beams or choices == 0:
            raise ValueError("proposal_fn must supply at least one candidate for each active beam")
        total = candidate_scores.view(batch_size, current_beams, choices)
        total = total + beam_scores.unsqueeze(-1)
        keep = min(num_beams, current_beams * choices)
        beam_scores, flat_indices = total.flatten(1).topk(keep, dim=1)
        parent = torch.div(flat_indices, choices, rounding_mode="floor")
        rows = candidates.reshape(batch_size, current_beams * choices, -1)
        tokens = rows[batch_rows[:, None], flat_indices]
        ancestry.append((tokens, parent))
        selected = tokens.reshape(batch_size * keep, 1, -1)
        if current_beams != 1 or keep != 1:
            offsets = batch_rows[:, None] * current_beams
            state = cache_manager.reorder(state, (parent + offsets).flatten())
        if step + 1 < max_new_tokens:
            # Parents are selected within each example. Its encoder memory is
            # identical across beams, so only a change in width needs a copy.
            if keep != current_beams:
                beam_memory = memory.repeat_interleave(keep, dim=0)
            prediction, state = decoder.forward_one_step(
                selected, beam_memory, incremental_state=state
            )
            prediction = prediction[:, -1:, :]
    # Trace only the winning beam. Copying every beam's growing history at
    # each step makes the total number of token copies quadratic in horizon.
    winner = torch.zeros_like(batch_rows)
    sequence = []
    for tokens, parents in reversed(ancestry):
        sequence.append(tokens[batch_rows, winner])
        winner = parents[batch_rows, winner]
    return torch.stack(sequence[::-1], dim=1), beam_scores[:, 0], state


def _replay_key_length(state, accepted, active):
    for layer in state.layers:
        attention = layer.self_attention
        cache = attention.cache
        if isinstance(cache, StaticKVCache):
            return cache.max_cache_len
        if isinstance(cache, PagedKVCache):
            lengths = cache.seq_len
        else:
            lengths = attention.get("dynamic_lengths")
            keys = attention.get("k", attention.get("kv_latent"))
            if lengths is None and keys is None:
                continue
            if lengths is None:
                lengths = keys.size(-2)
        if active is None and isinstance(lengths, int):
            return lengths + accepted
        lengths = lengths + (accepted if active is None else active.long() * accepted)
        return max(accepted, int(lengths.max()) if lengths.numel() else 0)
    return state.decoded_length + accepted


def _accepted_kwargs(kwargs, accepted, draft_length, state):
    """Shorten draft-aligned inputs when replaying a verified prefix."""
    result = dict(kwargs)
    replay_width = None
    for name in ("time_features", "mtp_targets", "active_mask"):
        if result.get(name) is not None:
            result[name] = result[name][:, :accepted]
    positions = result.get("position_offset")
    if isinstance(positions, torch.Tensor) and positions.ndim == 2:
        result["position_offset"] = positions[:, :accepted]
    if result.get("cache_position") is not None:
        result["cache_position"] = result["cache_position"][..., :accepted]
    if result.get("memory_mask") is not None:
        result["memory_mask"] = result["memory_mask"][..., :accepted, :]
    for name in ("tgt_mask", "tgt_key_padding_mask"):
        mask = result.get(name)
        if mask is not None:
            if name == "tgt_mask":
                mask = mask[..., :accepted, :]
            if mask.size(-1) == draft_length:
                mask = mask[..., :accepted]
            else:
                # Absolute columns survive replay up to its new key length.
                if replay_width is None:
                    replay_width = _replay_key_length(state, accepted, kwargs.get("cache_update_mask"))
                mask = mask[..., :replay_width]
            result[name] = mask
    return result


def speculative_decode(
    decoder: DecoderOwner,
    draft_tokens: torch.Tensor,
    memory: torch.Tensor,
    state: DecoderState,
    *,
    verifier_fn: Callable[[torch.Tensor, torch.Tensor], int] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, DecoderState, int]:
    start_decoded_length = state.decoded_length
    caches = [layer.self_attention.cache for layer in state.layers]
    # A recurrent summary, compacted cache, or overwritten static slot cannot
    # be rolled back by trimming a token axis. Verify on independent storage.
    isolate = kwargs.get("cache_position") is not None or any(
        "dynamic_lengths" in state.layers[i].self_attention
        or "sype_tau" in state.layers[i].self_attention
        or (caches[i] is None and kwargs.get("cache_update_mask") is not None)
        or decoder.config.layer_attention(i) != "standard"
        or decoder.config.for_layer(i).attention_options.get(
            "attention_matching", False
        )
        for i in range(len(caches))
    )
    if isolate:
        proposal = DecoderState.from_mapping(
            map_cache_state(state, torch.clone), num_layers=len(caches)
        )
        output, proposal = decoder.forward_multi_step(
            draft_tokens, memory, proposal, **kwargs
        )
        accepted = draft_tokens.size(1) if verifier_fn is None else max(
            0, min(int(verifier_fn(output, draft_tokens)), draft_tokens.size(1))
        )
        if accepted == draft_tokens.size(1):
            state.update(proposal)
        elif accepted:
            proposal = DecoderState.from_mapping(
                map_cache_state(state, torch.clone), num_layers=len(caches)
            )
            output, proposal = decoder.forward_multi_step(
                draft_tokens[:, :accepted],
                memory,
                proposal,
                **_accepted_kwargs(kwargs, accepted, draft_tokens.size(1), state),
            )
            state.update(proposal)
        return output[:, :accepted], state, accepted

    start_lengths = [
        cache.get_seq_lengths()
        if isinstance(cache, (StaticKVCache, PagedKVCache))
        else cache.get_seq_length()
        if cache is not None
        else None
        for cache in caches
    ]
    # Dynamic tensors and call metadata are replaced on append. Stage those
    # bindings separately while sharing the append-only static/paged storage.
    proposal = DecoderState.from_mapping(
        {**state, "layers": [
            {"self_attn": dict(layer.self_attention), "cross_attn": dict(layer.cross_attention)}
            for layer in state.layers
        ]}, num_layers=len(caches),
    )
    accepted = 0
    try:
        output, proposal = decoder.forward_multi_step(draft_tokens, memory, proposal, **kwargs)
        accepted = draft_tokens.size(1) if verifier_fn is None else max(
            0, min(int(verifier_fn(output, draft_tokens)), draft_tokens.size(1))
        )
    finally:
        if accepted != draft_tokens.size(1):
            for start, layer in zip(start_lengths, proposal.layers, strict=True):
                cache = layer.self_attention.cache
                if isinstance(cache, StaticKVCache) and isinstance(start, torch.Tensor):
                    cache.truncate_rows(start + accepted)
                elif isinstance(cache, PagedKVCache) and isinstance(start, torch.Tensor):
                    cache.rollback_appends(start + accepted)
                elif accepted and isinstance(cache, PagedKVCache) and start is None:
                    cache.crop(accepted)
                elif start is not None and cache is not None:
                    cache.crop(start + accepted)
                elif accepted and cache is None:
                    rejected = draft_tokens.size(1) - accepted
                    for key, axis in (("kv_latent", 1), ("k", 2), ("v", 2)):
                        tensor = layer.self_attention.get(key)
                        if isinstance(tensor, torch.Tensor):
                            layer.self_attention[key] = tensor.narrow(axis, 0, tensor.size(axis) - rejected)
            proposal.decoded_length = start_decoded_length + accepted
            if accepted and "row_position_offsets" in proposal:
                offsets = proposal["row_position_offsets"]
                active = kwargs.get("cache_update_mask")
                rejected = draft_tokens.size(1) - accepted
                positions = kwargs.get("position_offset")
                if isinstance(positions, torch.Tensor) and positions.ndim == 2:
                    following = positions[:, accepted - 1].to(offsets) + 1
                    if active is not None:
                        following = torch.where(active.to(device=offsets.device, dtype=torch.bool), following, offsets)
                else:
                    following = offsets - (rejected if active is None else active.to(offsets) * rejected)
                proposal["row_position_offsets"] = following
    if accepted:
        state.update(proposal)
    return output[:, :accepted], state, accepted


class GenerationEngine:
    def __init__(self, decoder: DecoderOwner, cache: DecoderCacheManager) -> None:
        self.decoder = decoder
        self.cache = cache

    def speculative_decode(
        self,
        draft_tokens: torch.Tensor,
        memory: torch.Tensor,
        incremental_state: DecoderState,
        *,
        verifier_fn: Callable[[torch.Tensor, torch.Tensor], int] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, DecoderState, int]:
        return speculative_decode(
            self.decoder,
            draft_tokens,
            memory,
            incremental_state,
            verifier_fn=verifier_fn,
            **kwargs,
        )

    def compile_prefill(self, **options: Any):
        return torch.compile(self.decoder.prefill, **options)

    def compile_decode(self, **options: Any):
        return torch.compile(self.decoder.decode, **options)

    @torch.no_grad()
    def generate(
        self,
        initial_tgt: torch.Tensor,
        memory: torch.Tensor,
        max_new_tokens: int | None = None,
        *,
        generation_config: GenerationConfig | None = None,
        incremental_state: DecoderState | None = None,
        feedback_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        memory_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
        return_dict: bool | None = None,
    ) -> torch.Tensor | TransformerGenerationOutput:
        if generation_config is None:
            generation_config = GenerationConfig(
                max_new_tokens=1 if max_new_tokens is None else max_new_tokens
            )
        elif max_new_tokens is not None:
            raise ValueError(
                "max_new_tokens belongs to GenerationConfig; do not pass both"
            )
        max_new_tokens = generation_config.max_new_tokens
        return_dict = (
            generation_config.return_dict if return_dict is None else return_dict
        )
        if feedback_fn is None and self.decoder.config.output_size != initial_tgt.size(
            -1
        ):
            raise ValueError(
                "output_size must match decoder input width unless feedback_fn is provided"
            )
        state = incremental_state
        if max_new_tokens == 0:
            sequences = initial_tgt.new_empty(
                initial_tgt.size(0), 0, self.decoder.config.output_size
            )
        else:
            output, state = self.decoder.forward_one_step(
                initial_tgt,
                memory,
                incremental_state=state,
                memory_mask=memory_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            generated = []
            for step in range(max_new_tokens):
                prediction = output[:, -1:, :]
                generated.append(prediction)
                if step + 1 == max_new_tokens:
                    break
                next_input = (
                    feedback_fn(prediction, step) if feedback_fn else prediction
                )
                output, state = self.decoder.forward_one_step(
                    next_input,
                    memory,
                    incremental_state=state,
                    memory_mask=memory_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
            sequences = torch.cat(generated, dim=1)
        return (
            TransformerGenerationOutput(sequences, state) if return_dict else sequences
        )

    def beam_search(
        self,
        initial_tgt: torch.Tensor,
        memory: torch.Tensor,
        max_new_tokens: int,
        num_beams: int,
        proposal_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, DecoderState]:
        return beam_search(
            self.decoder,
            self.cache,
            initial_tgt,
            memory,
            max_new_tokens,
            num_beams,
            proposal_fn,
        )


__all__ = ["GenerationEngine", "beam_search", "speculative_decode"]
