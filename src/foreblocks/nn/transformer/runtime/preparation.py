"""Input adaptation, patch masks, and per-call decoder state preparation.

Preparation normalizes tensors and cache coordinates without executing layers.
Both encoder and decoder stacks consume the typed Prepared* results here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn

from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.cache.paged import PagedKVCache
from foreblocks.nn.embeddings.patching import (
    PatchInfo,
    PatchTokenizer,
    patchify_padding_mask,
)
from foreblocks.nn.transformer.config import TransformerConfig
from foreblocks.nn.transformer.runtime.routing import patchify_gateskip_active_mask
from foreblocks.nn.transformer.runtime.state import DecoderLayerState, DecoderState


@dataclass(frozen=True)
class PreparedDecoderState:
    state: DecoderState | None
    layer_states: list[DecoderLayerState | None]
    cache_position: torch.Tensor | None
    cache_update_mask: torch.Tensor | None
    position_offset: torch.Tensor | int | None

    def target_padding(self, mask, target):
        """Select padding for new tokens from a chunk-local or cache-wide mask."""
        if mask is None or mask.shape == target.shape[:2] or self.state is None:
            return mask
        if mask.ndim != 2 or mask.size(0) != target.size(0) or mask.size(1) <= target.size(1):
            return mask  # The attention backend validates incompatible mask shapes.
        steps = torch.arange(target.size(1), device=target.device)
        positions = steps + self.state.decoded_length
        for layer in self.state.layers:
            attention = layer.self_attention
            cache = attention.cache
            if isinstance(cache, StaticKVCache):
                positions = self.cache_position
            elif isinstance(cache, PagedKVCache):
                positions = cache.seq_len[:, None] + steps
            elif "dynamic_lengths" in attention:
                positions = attention["dynamic_lengths"][:, None] + steps
            else:
                keys = attention.get("k", attention.get("kv_latent"))
                if keys is None:
                    continue
                positions = keys.size(-2) + steps
            break
        positions = positions.expand(target.size(0), -1)
        outside = (positions < 0) | (positions >= mask.size(1))
        return mask.gather(1, positions.clamp(0, mask.size(1) - 1)).masked_fill(outside, True)


def prepare_decoder_state(
    state: dict[str, Any] | DecoderState | None,
    *,
    num_layers: int,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    cache_position: torch.Tensor | None,
    cache_update_mask: torch.Tensor | None,
    position_offset: torch.Tensor | int | None,
) -> PreparedDecoderState:
    """Normalize incremental state and attach per-call cache coordinates."""
    state = DecoderState.coerce(state, num_layers=num_layers)
    cache = next(
        (c for layer in state.layers if (c := layer.self_attention.cache) is not None),
        None,
    ) if state is not None else None
    if cache_position is None:
        if isinstance(cache, (StaticKVCache, PagedKVCache)):
            lengths = (
                cache.lengths
                if isinstance(cache, StaticKVCache)
                else cache.logical_seq_len
            )
            cache_position = lengths[:, None] + torch.arange(
                sequence_length, device=device, dtype=torch.long
            )

    if cache_update_mask is not None:
        cache_update_mask = cache_update_mask.to(device=device, dtype=torch.bool)
        if cache_update_mask.shape != (batch_size,):
            raise ValueError("cache_update_mask must have shape [B]")

    if cache_position is not None:
        cache_position = cache_position.to(device=device, dtype=torch.long)
        if cache_position.ndim == 1:
            cache_position = cache_position.unsqueeze(0).expand(batch_size, -1)
        if cache_position.shape != (batch_size, sequence_length):
            raise ValueError(
                "cache_position must be [T] or [B,T], got "
                f"{tuple(cache_position.shape)}"
            )
        if cache_update_mask is not None and isinstance(cache, StaticKVCache):
            # Finished rows can already be at capacity. Their placeholder
            # coordinates must be safe for both positional embeddings and KV writes.
            if position_offset is None:
                offset = cache_position[:, 0]
                position_offset = torch.where(
                    cache_update_mask,
                    offset,
                    offset.clamp(0, max(0, cache.max_cache_len - sequence_length)),
                )
        if position_offset is None:
            position_offset = cache_position[:, 0]

    if position_offset is None and state is not None:
        position_offset = state.get("row_position_offsets", state.decoded_length or None)

    layer_states: list[DecoderLayerState | None] = (
        list(state.layers) if state is not None else [None] * num_layers
    )
    if state is not None:
        for layer_state in layer_states:
            if layer_state is None:
                continue
            self_state = layer_state.self_attention
            self_state.cache_position = cache_position
            self_state.cache_update_mask = cache_update_mask

    return PreparedDecoderState(
        state=state,
        layer_states=layer_states,
        cache_position=cache_position,
        cache_update_mask=cache_update_mask,
        position_offset=position_offset,
    )


def positions_from_offset(
    offset: torch.Tensor | int,
    *,
    batch_size: int,
    length: int,
    device: torch.device,
) -> torch.Tensor:
    """Absolute ``[B, T]`` positions for a chunk starting at ``offset``."""
    if isinstance(offset, int):
        positions = torch.arange(offset, offset + length, device=device, dtype=torch.long)
        return positions.unsqueeze(0).expand(batch_size, -1)
    start = offset.to(device=device, dtype=torch.long)
    if start.shape == (batch_size, length):
        return start
    if start.ndim > 1 or (start.ndim == 1 and start.size(0) != batch_size):
        raise ValueError(
            f"position_offset tensor must be scalar, [B], or [B,T], got {tuple(start.shape)}"
        )
    start = start.reshape(-1, 1)
    if length == 1:
        return start.expand(batch_size, 1)
    if batch_size and start.stride(0) == 0:
        start = start[:1]
    steps = torch.arange(length, device=device, dtype=torch.long)
    return (start + steps).expand(batch_size, length)


def validate_memory_padding_mask(
    memory: torch.Tensor, mask: torch.Tensor | None
) -> None:
    if mask is not None and mask.shape[:2] != memory.shape[:2]:
        raise ValueError(
            f"memory_key_padding_mask shape {tuple(mask.shape)} must match "
            f"memory [B,Tm]=[{memory.shape[0]},{memory.shape[1]}]"
        )


class EncoderPreparationOwner(Protocol):
    config: TransformerConfig
    input_adapter: nn.Module
    patcher: PatchTokenizer
    missing_token: torch.Tensor | None

    def _channel_patchify(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, PatchInfo]: ...


@dataclass(frozen=True)
class PreparedEncoderInput:
    hidden_states: torch.Tensor
    padding_mask: torch.Tensor | None
    active_mask: torch.Tensor | None
    patch_info: PatchInfo | None


def prepare_encoder_input(
    owner: EncoderPreparationOwner,
    src: torch.Tensor,
    padding_mask: torch.Tensor | None,
    active_mask: torch.Tensor | None,
    value_mask: torch.Tensor | None = None,
) -> PreparedEncoderInput:
    """Project or patch encoder input and transform its token-aligned masks."""
    if src.ndim != 3:
        raise ValueError(f"encoder expects src [B,T,C], got {tuple(src.shape)}")
    _, sequence_length, input_size = src.shape
    config = owner.config
    if config.input_size != input_size:
        raise ValueError(f"Expected input size {config.input_size}, got {input_size}")
    if sequence_length > config.max_seq_len and config.patching == "none":
        raise ValueError(
            f"Sequence length {sequence_length} exceeds max {config.max_seq_len}"
        )

    if config.variate_attention:
        batch_size, _, num_variates = src.shape
        value_mask_bvt = None
        if value_mask is not None:
            if value_mask.shape == (batch_size, sequence_length):
                value_mask_bvt = value_mask[:, None, :].expand(-1, num_variates, -1)
            elif value_mask.shape == (batch_size, num_variates, sequence_length):
                value_mask_bvt = value_mask
            elif value_mask.shape == (batch_size, sequence_length, num_variates):
                value_mask_bvt = value_mask.transpose(1, 2)
            else:
                raise ValueError(
                    "value_mask must be [B,T], [B,V,T], or [B,T,V], got "
                    f"{tuple(value_mask.shape)}"
                )
            value_mask_bvt = value_mask_bvt.to(device=src.device, dtype=torch.bool)
            src = src.masked_fill(value_mask_bvt.transpose(1, 2), 0.0)

        def expand_variate_mask(mask: torch.Tensor | None, name: str):
            if mask is None:
                return None
            if mask.shape == (batch_size, sequence_length):
                mask = mask[:, None, :].expand(-1, num_variates, -1)
            elif mask.shape == (batch_size, sequence_length, num_variates):
                mask = mask.transpose(1, 2)
            elif mask.shape != (batch_size, num_variates, sequence_length):
                raise ValueError(
                    f"{name} must be [B,T], [B,V,T], or [B,T,V], "
                    f"got {tuple(mask.shape)}"
                )
            return mask.reshape(batch_size * num_variates, sequence_length)

        padding_mask = expand_variate_mask(padding_mask, "src_key_padding_mask")
        active_mask = expand_variate_mask(active_mask, "gateskip_active_mask")

        hidden_states = src.transpose(1, 2).reshape(
            batch_size * num_variates, sequence_length, 1
        )
        if padding_mask is not None:
            hidden_states = hidden_states.masked_fill(padding_mask.unsqueeze(-1), 0)
        hidden_states = owner.input_adapter(hidden_states)
        if value_mask_bvt is not None:
            if owner.missing_token is None:
                raise RuntimeError("variate value masking requires a missing token")
            flat_value_mask = value_mask_bvt.reshape(
                batch_size * num_variates, sequence_length, 1
            )
            hidden_states = (
                hidden_states
                + flat_value_mask.to(dtype=hidden_states.dtype) * owner.missing_token
            )

        patch_info = None
        if config.patching == "shared":
            hidden_states, patch_info = owner.patcher(hidden_states)
            padding_mask, active_mask = _patchify_masks(
                config, padding_mask, active_mask, sequence_length
            )

        token_length = hidden_states.shape[1]
        if token_length > config.max_seq_len:
            raise ValueError(
                f"Encoder token length {token_length} exceeds "
                f"max_seq_len={config.max_seq_len}"
            )
        hidden_states = hidden_states.reshape(
            batch_size, num_variates, token_length, -1
        )
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(batch_size, num_variates, token_length)
        if active_mask is not None:
            active_mask = active_mask.reshape(batch_size, num_variates, token_length)
        return PreparedEncoderInput(
            hidden_states, padding_mask, active_mask, patch_info
        )

    if value_mask is not None:
        raise ValueError("value_mask requires variate_attention=True")
    if padding_mask is not None:
        src = src.masked_fill(padding_mask.unsqueeze(-1), 0)
    if config.patching == "channel":
        hidden_states, patch_info = owner._channel_patchify(src)
    else:
        hidden_states = owner.input_adapter(src)
        if config.patching == "none":
            return PreparedEncoderInput(hidden_states, padding_mask, active_mask, None)
        hidden_states, patch_info = owner.patcher(hidden_states)

    if hidden_states.shape[1] > config.max_seq_len:
        raise ValueError(
            f"Encoder patch token length {hidden_states.shape[1]} exceeds "
            f"max_seq_len={config.max_seq_len}. Increase max_seq_len or adjust "
            "patch_len/patch_stride."
        )
    padding_mask, active_mask = _patchify_masks(
        config, padding_mask, active_mask, sequence_length
    )
    return PreparedEncoderInput(hidden_states, padding_mask, active_mask, patch_info)


def _patchify_masks(
    config: TransformerConfig,
    padding_mask: torch.Tensor | None,
    active_mask: torch.Tensor | None,
    sequence_length: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    geometry = dict(
        T=sequence_length,
        patch_len=config.patch_len,
        stride=config.patch_stride,
        pad_end=config.patch_pad_end,
    )
    return (
        patchify_padding_mask(padding_mask, **geometry),
        patchify_gateskip_active_mask(active_mask, **geometry),
    )


__all__ = [
    "PreparedDecoderState",
    "prepare_decoder_state",
    "positions_from_offset",
    "validate_memory_padding_mask",
    "EncoderPreparationOwner",
    "PreparedEncoderInput",
    "prepare_encoder_input",
]
