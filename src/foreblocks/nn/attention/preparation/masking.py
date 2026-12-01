"""Centralized attention-mask normalization and cache-aware construction."""

from __future__ import annotations

import torch


class AttentionMaskProcessor:
    """Own mask normalization, composition, slicing, and window construction."""

    def normalize(
        self,
        mask: torch.Tensor,
        *,
        batch_size: int,
        num_heads: int,
        query_length: int,
        key_length: int,
    ) -> torch.Tensor:
        return normalize_blocked_mask(
            mask,
            batch_size=batch_size,
            num_heads=num_heads,
            query_length=query_length,
            key_length=key_length,
        )

    def apply(
        self,
        scores: torch.Tensor,
        attention_mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        key_length = scores.shape[-1]
        blocked = build_attention_mask(
            query=scores,
            key_length=key_length,
            attention_mask=attention_mask,
            padding_mask=padding_mask,
        )
        return scores if blocked is None else scores.masked_fill(blocked, float("-inf"))

    def slice(
        self,
        mask: torch.Tensor | None,
        *,
        batch_size: int,
        num_heads: int,
        query_slice: slice,
        key_slice: slice,
        query_length: int,
        key_length: int,
    ) -> torch.Tensor | None:
        if mask is None:
            return None
        normalized = self.normalize(
            mask,
            batch_size=batch_size,
            num_heads=num_heads,
            query_length=query_length,
            key_length=key_length,
        )
        return normalized[:, :, query_slice, key_slice]

    @staticmethod
    def sliding_window(
        query_length: int,
        key_length: int,
        *,
        window_size: int,
        device: torch.device,
        is_causal: bool = True,
        q_start_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_index = torch.arange(query_length, device=device).unsqueeze(1)
        key_index = torch.arange(key_length, device=device).unsqueeze(0)
        if q_start_pos is not None:
            # Shared windows are [Tq,Tk]; per-sequence cache offsets produce
            # [B,1,Tq,Tk] for broadcasting over attention heads.
            query_index = query_index.view(1, 1, query_length, 1)
            query_index = query_index + q_start_pos.to(device=device).reshape(
                -1, 1, 1, 1
            )
            key_index = key_index.view(1, 1, 1, key_length)
        if is_causal:
            return (key_index > query_index) | (
                key_index < query_index - window_size + 1
            )
        half_window = window_size // 2
        return (key_index < query_index - half_window) | (
            key_index > query_index + half_window
        )


def normalize_blocked_mask(
    mask: torch.Tensor,
    *,
    batch_size: int,
    num_heads: int,
    query_length: int,
    key_length: int,
) -> torch.Tensor:
    if mask.ndim not in (2, 3, 4):
        raise ValueError("attention mask must be 2D, 3D, or 4D")
    if mask.shape[-2:] != (query_length, key_length):
        raise ValueError(
            f"attention mask shape {tuple(mask.shape[-2:])} must be "
            f"{(query_length, key_length)}"
        )
    blocked = mask.bool()
    if blocked.dim() == 2:
        blocked = blocked.view(1, 1, query_length, key_length)
    elif blocked.dim() == 3:
        blocked = blocked.view(blocked.shape[0], 1, query_length, key_length)
    if blocked.shape[0] not in (1, batch_size):
        raise ValueError("attention mask batch dimension is incompatible")
    if blocked.shape[1] not in (1, num_heads):
        raise ValueError("attention mask head dimension is incompatible")
    return blocked.expand(
        batch_size if blocked.shape[0] == 1 else blocked.shape[0],
        num_heads if blocked.shape[1] == 1 else blocked.shape[1],
        -1,
        -1,
    )


def _unique_mask_entries(mask: torch.Tensor) -> torch.Tensor:
    return mask[
        tuple(
            slice(0, 1) if stride == 0 and size > 1 else slice(None)
            for size, stride in zip(mask.shape, mask.stride())
        )
    ]


def align_static_chunk_mask(
    mask: torch.Tensor,
    positions: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Scatter chunk-local blocked keys to their cache slots, leaving history visible."""
    batch, chunk = positions.shape
    values = mask.expand(batch, *mask.shape[1:])
    index = positions.reshape(batch, *([1] * (values.ndim - 2)), chunk)
    result = values.new_zeros((*values.shape[:-1], capacity), dtype=torch.bool)
    return result.scatter_(-1, index.expand_as(values), values.bool())


def build_attention_mask(
    *,
    query: torch.Tensor,
    key_length: int,
    attention_mask: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    cache_position: torch.Tensor | None = None,
    key_lengths: torch.Tensor | None = None,
) -> torch.Tensor | None:
    batch_size, num_heads, query_length, _ = query.shape
    blocked = None
    if attention_mask is not None:
        blocked = normalize_blocked_mask(
            attention_mask,
            batch_size=batch_size,
            num_heads=num_heads,
            query_length=query_length,
            key_length=key_length,
        )
        blocked = _unique_mask_entries(blocked)
    if padding_mask is not None:
        padding = padding_mask.to(device=query.device, dtype=torch.bool)
        if padding.shape != (batch_size, key_length):
            raise ValueError(
                f"padding mask shape {tuple(padding.shape)} must be "
                f"{(batch_size, key_length)}"
            )
        padding = padding.view(batch_size, 1, 1, key_length)
        blocked = padding if blocked is None else blocked | padding
    if key_lengths is not None:
        unused = torch.arange(key_length, device=query.device).view(1, 1, 1, -1)
        unused = unused >= key_lengths.to(query.device).view(batch_size, 1, 1, 1)
        blocked = unused if blocked is None else blocked | unused
    if is_causal:
        if cache_position is None:
            query_positions = torch.arange(query_length, device=query.device)
            query_positions = query_positions.view(1, 1, query_length, 1)
        else:
            positions = cache_position.to(device=query.device, dtype=torch.long)
            if positions.dim() == 1:
                positions = positions.unsqueeze(0).expand(batch_size, -1)
            if positions.shape != (batch_size, query_length):
                raise ValueError("cache_position must have shape [B, Tq] or [Tq]")
            query_positions = positions.view(batch_size, 1, query_length, 1)
        key_positions = torch.arange(key_length, device=query.device).view(1, 1, 1, -1)
        causal = key_positions > query_positions
        blocked = causal if blocked is None else blocked | causal
    if blocked is not None:
        blocked = blocked.expand(batch_size, num_heads, query_length, key_length)
    return blocked


def to_additive_mask(blocked: torch.Tensor | None, *, dtype: torch.dtype):
    if blocked is None:
        return None
    # Expanded masks share storage across batch/head/query axes. Convert only
    # unique entries so SDPA can broadcast without a dense additive allocation.
    blocked = _unique_mask_entries(blocked)
    return torch.full_like(blocked, float("-inf"), dtype=dtype).masked_fill_(
        ~blocked, 0.0
    )


__all__ = [
    "AttentionMaskProcessor",
    "build_attention_mask",
    "normalize_blocked_mask",
    "to_additive_mask",
]
