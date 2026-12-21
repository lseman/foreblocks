"""Typed runtime state for incremental decoding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch

from foreblocks.nn.attention.cache.base import KVCacheProtocol


class AttentionCacheState(dict[str, Any]):
    def clear(self) -> None:
        super().clear()
        self.__dict__.pop("_delta_memory", None)

    def __getstate__(self) -> dict[str, Any]:
        # Encoder summaries hold live tensors and are rebuilt by cross-attention.
        return {k: v for k, v in vars(self).items() if k != "_delta_memory"}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> AttentionCacheState:
        return value if isinstance(value, cls) else cls(value or {})

    @property
    def cache(self) -> KVCacheProtocol | None:
        for key in ("static_cache", "paged_cache"):
            value = self.get(key)
            if isinstance(value, KVCacheProtocol):
                return value
        return None

    @property
    def cache_position(self) -> torch.Tensor | None:
        value = self.get("cache_position")
        return value if isinstance(value, torch.Tensor) else None

    @cache_position.setter
    def cache_position(self, value: torch.Tensor | None) -> None:
        if value is None:
            self.pop("cache_position", None)
        else:
            self["cache_position"] = value

    @property
    def cache_update_mask(self) -> torch.Tensor | None:
        value = self.get("cache_update_mask")
        return value if isinstance(value, torch.Tensor) else None

    @cache_update_mask.setter
    def cache_update_mask(self, value: torch.Tensor | None) -> None:
        if value is None:
            self.pop("cache_update_mask", None)
        else:
            self["cache_update_mask"] = value


class DecoderLayerState(dict[str, AttentionCacheState]):
    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> DecoderLayerState:
        value = value or {}
        return cls(
            self_attn=AttentionCacheState.from_mapping(value.get("self_attn")),
            cross_attn=AttentionCacheState.from_mapping(value.get("cross_attn")),
        )

    @property
    def self_attention(self) -> AttentionCacheState:
        return self["self_attn"]

    @property
    def cross_attention(self) -> AttentionCacheState:
        return self["cross_attn"]


class DecoderState(dict[str, Any]):
    @classmethod
    def coerce(
        cls,
        value: Mapping[str, Any] | None,
        *,
        num_layers: int,
        create: bool = False,
    ) -> DecoderState | None:
        """Normalize the public mapping representation at the decoder boundary."""
        if value is None and not create:
            return None
        if isinstance(value, cls):
            if len(value.layers) != num_layers:
                raise ValueError(
                    f"decoder state has {len(value.layers)} layers; expected {num_layers}"
                )
            return value
        raw = dict(value or {})
        raw_layers: Iterable[Mapping[str, Any] | None] = raw.get("layers") or ()
        parsed_layers = [DecoderLayerState.from_mapping(item) for item in raw_layers]
        if parsed_layers and len(parsed_layers) != num_layers:
            raise ValueError(
                f"decoder state has {len(parsed_layers)} layers; expected {num_layers}"
            )
        if not parsed_layers:
            parsed_layers = [
                DecoderLayerState.from_mapping(None) for _ in range(num_layers)
            ]
        raw["layers"] = parsed_layers
        return cls(raw)

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any] | None, *, num_layers: int
    ) -> DecoderState:
        """Construct a state, including an empty state when ``value`` is absent."""
        state = cls.coerce(value, num_layers=num_layers, create=True)
        assert state is not None
        return state

    @property
    def layers(self) -> list[DecoderLayerState]:
        return self["layers"]

    @property
    def decoded_length(self) -> int:
        return int(self.get("_decoded_len", 0))

    @decoded_length.setter
    def decoded_length(self, value: int) -> None:
        self["_decoded_len"] = int(value)


__all__ = [
    "AttentionCacheState",
    "DecoderLayerState",
    "DecoderState",
]
