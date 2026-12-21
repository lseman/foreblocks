"""Persistence and batch reordering for typed decoder cache state."""

from __future__ import annotations

from os import PathLike
from typing import Any, cast

import torch

from foreblocks.nn.attention.cache.base import (
    cache_state_dict,
    load_cache_state_dict,
)
from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.cache.paged import PagedKVCache
from foreblocks.nn.transformer.runtime.contracts import DecoderOwner
from foreblocks.nn.transformer.runtime.state import (
    AttentionCacheState,
    DecoderLayerState,
    DecoderState,
)


class DecoderCacheManager:
    def __init__(self, decoder: DecoderOwner) -> None:
        self.decoder = decoder

    @staticmethod
    def _batch_size(state: DecoderState) -> int | None:
        if "batch_size" in state:
            return state["batch_size"]
        # Older snapshots can recover the batch dimension from cached rows.
        for layer in state.layers:
            attention = layer.self_attention
            cache = attention.cache
            if isinstance(cache, StaticKVCache):
                return cache.lengths.size(0)
            if isinstance(cache, PagedKVCache):
                return cache.B
            for key, value in attention.items():
                row_state = key in {"k", "kv_latent", "dynamic_lengths", "k_sum", "S"} or key.endswith(("_state", "_S"))
                if row_state and isinstance(value, torch.Tensor) and value.ndim:
                    return value.size(0)
        return None

    def reorder(self, state: DecoderState, beam_idx: torch.Tensor) -> DecoderState:
        if beam_idx.ndim != 1 or beam_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("beam_idx must be a vector of integer indices")
        batch_size = self._batch_size(state)
        max_beam = None
        if batch_size is not None and beam_idx.numel():
            if ((beam_idx < 0) | (beam_idx >= batch_size)).any():
                raise IndexError("beam index outside the decoder cache batch")

        def select(value: Any) -> Any:
            nonlocal max_beam
            if isinstance(value, (StaticKVCache, PagedKVCache)):
                return value.batch_select(cast(torch.LongTensor, beam_idx))
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                if batch_size is not None:
                    if value.size(0) == batch_size:
                        return value.index_select(0, beam_idx.to(value.device))
                    return value
                if beam_idx.numel() and max_beam is None:
                    max_beam = int(beam_idx.max().item())
                if max_beam is not None and value.size(0) > max_beam:
                    return value.index_select(0, beam_idx.to(value.device))
                return value
            if isinstance(value, AttentionCacheState):
                return AttentionCacheState(
                    {key: select(item) for key, item in value.items()}
                )
            if isinstance(value, DecoderLayerState):
                return DecoderLayerState(
                    self_attn=select(value.self_attention),
                    cross_attn=select(value.cross_attention),
                )
            if isinstance(value, dict):
                return {key: select(item) for key, item in value.items()}
            if isinstance(value, list):
                return [select(item) for item in value]
            if isinstance(value, tuple):
                return tuple(select(item) for item in value)
            return value

        selected = {key: select(value) for key, value in state.items()}
        if batch_size is not None:
            selected["batch_size"] = beam_idx.numel()
        return DecoderState(selected)

    def state_dict(self, state: DecoderState) -> dict[str, Any]:
        return cast(dict[str, Any], cache_state_dict(state))

    def load_state_dict(
        self, state: dict[str, Any], *, device: torch.device | str | None = None
    ) -> DecoderState:
        if device is None:
            device = next(self.decoder.parameters()).device
        loaded = load_cache_state_dict(state, device=device)
        return DecoderState.from_mapping(
            loaded, num_layers=self.decoder.config.effective_depth
        )

    def offload(self, state: DecoderState) -> dict[str, Any]:
        return self.state_dict(state)

    def save(self, state: DecoderState, path: str | PathLike[str]) -> None:
        torch.save(self.state_dict(state), path)

    def load(
        self, path: str | PathLike[str], *, device: torch.device | str | None = None
    ) -> DecoderState:
        snapshot = torch.load(path, map_location="cpu", weights_only=False)
        return self.load_state_dict(snapshot, device=device)


__all__ = ["DecoderCacheManager"]
