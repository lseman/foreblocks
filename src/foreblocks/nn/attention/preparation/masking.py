"""Centralized attention-mask normalization and cache-aware construction."""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.cache.paged import PagedKVCache


def packed_layout(offsets: torch.Tensor, batch: int, length: int) -> tuple[int, bool]:
    """Validate cumulative offsets and return maximum segment length and row alignment."""
    total = batch * length
    if offsets.numel() <= 257:
        # For small packs a single host read is cheaper than launching several
        # CUDA reductions and synchronizing to retrieve their scalar results.
        points = offsets.tolist()
        lengths = [end - start for start, end in itertools.pairwise(points)]
        valid = points[0] == 0 and points[-1] == total and min(lengths) >= 0
        longest = max(lengths)
        aligned = (
            batch <= 1 or not length
            or (batch < len(points) and set(range(length, total, length)).issubset(points))
        )
    else:
        valid = (offsets[0] == 0) & (offsets[-1] == total) & (offsets[1:] >= offsets[:-1]).all()
        longest = offsets.diff().max()
        if batch > 1 and length and batch < offsets.numel():
            bounds = torch.arange(1, batch, device=offsets.device) * length
            indices = torch.searchsorted(offsets.contiguous(), bounds).clamp_max(offsets.numel() - 1)
            aligned = (offsets[indices] == bounds).all()
            valid, longest, aligned = torch.stack((valid, longest, aligned)).tolist()
        else:
            aligned = batch <= 1 or not length
            valid, longest = torch.stack((valid, longest)).tolist()
    if not valid:
        raise ValueError("cu_seqlens must span all tokens in nondecreasing order")
    return longest, bool(aligned)


def query_positions(offset, length):
    if offset is None or offset.ndim == 2:
        return offset
    return offset[:, None] + torch.arange(length, device=offset.device)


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
            query_index = query_positions(q_start_pos.to(device), query_length)[:, None, :, None]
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
    if capacity == 0:
        return result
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
    return torch.zeros_like(blocked, dtype=dtype).masked_fill_(blocked, float("-inf"))


__all__ = [
    "AttentionMaskProcessor",
    "build_attention_mask",
    "normalize_blocked_mask",
    "to_additive_mask",
]


def validate_cache_masks(state, query, count, heads, paged, attention_mask, padding_mask):
    """Check external mask shapes against the proposed cache write."""
    batch, chunk = query.shape[:2]
    if attention_mask is not None:
        shape = attention_mask.shape
        if (
            len(shape) not in (2, 3, 4) or shape[-2] != chunk
            or (len(shape) >= 3 and shape[0] not in (1, batch))
            or (len(shape) == 4 and shape[1] not in (1, heads))
        ):
            raise ValueError("attention mask must broadcast to [B, H, query_length, key_length]")
    if padding_mask is not None and (padding_mask.ndim != 2 or padding_mask.size(0) != batch):
        raise ValueError("key_padding_mask must have shape [B, key_length]")
    widths = []
    for mask in (attention_mask, padding_mask):
        if mask is not None:
            if mask.device != query.device:
                raise ValueError("cached attention masks must be on the query device")
            if mask.size(-1) != chunk:
                widths.append(mask.size(-1))
    if not widths:
        return
    static = state.get("static_cache")
    if isinstance(static, StaticKVCache):
        capacity = static.max_cache_len
    else:
        active = state.get("cache_update_mask")
        if active is not None and active.shape != (batch,):
            raise ValueError("cache_update_mask must have shape [B]")
        if paged:
            cache = state.get("paged_cache")
            lengths = cache.seq_len if cache is not None else 0
            if active is not None:
                lengths = lengths + active.to(device=query.device, dtype=torch.bool) * count
            else:
                lengths = lengths + count
            capacity = lengths
            if isinstance(lengths, torch.Tensor):
                capacity = int(lengths.max().item()) if lengths.numel() else 0
        else:
            previous = state.get("k", state.get("kv_latent"))
            stored = previous.size(-2) if previous is not None else 0
            capacity = stored + count
            if active is not None and batch:
                lengths = state.get("dynamic_lengths", stored) + active.to(device=query.device, dtype=torch.bool) * count
                capacity = max(count, int(lengths.max().item()))
    for width in widths:
        if width != capacity and not chunk < width < capacity:
            raise ValueError(f"mask key length {width} is incompatible with cache capacity {capacity}")


def align_dense_cache_masks(
    layer_state, q, k, q_start_pos, attn_mask, key_padding_mask
):
    """Align chunk-local masks and exclude unwritten KV slots per batch row."""
    if not layer_state:
        return attn_mask, key_padding_mask
    static = layer_state.get("static_cache")
    paged = layer_state.get("paged_cache")
    if isinstance(static, StaticKVCache):
        lengths = static.lengths
    elif isinstance(paged, PagedKVCache):
        lengths = paged.seq_len
    else:
        lengths = layer_state.get("dynamic_lengths")
    if lengths is None:
        # Uniform dynamic storage has no unused tail but can still receive
        # chunk-local masks on a continuation.
        if q_start_pos is None or all(
            mask is None or mask.size(-1) == k.size(2) for mask in (attn_mask, key_padding_mask)
        ):
            return attn_mask, key_padding_mask
    return align_cache_masks(q, k.size(2), lengths, q_start_pos,
                             layer_state.get("cache_update_mask"), attn_mask, key_padding_mask,
                             occupied=static.occupied if isinstance(static, StaticKVCache) else None)


def align_cache_masks(q, capacity, lengths, q_start_pos, update_mask, attn_mask, key_padding_mask, *, occupied=None):
    """Place caller masks on the cached key axis and block each row's unused tail."""
    B, _, T_q, _ = q.shape
    local_attention = attn_mask is not None and attn_mask.size(-1) == T_q
    local_padding = key_padding_mask is not None and key_padding_mask.shape == (
        B,
        T_q,
    )
    if capacity != T_q and (local_attention or local_padding):
        starts = lengths - T_q if q_start_pos is None else q_start_pos
        positions = starts if starts.ndim == 2 else starts[:, None] + torch.arange(T_q, device=q.device)
        if update_mask is not None:
            positions = torch.where(
                update_mask.to(q.device)[:, None], positions, 0
            )
        if local_attention:
            mask = normalize_blocked_mask(
                attn_mask, batch_size=B, num_heads=q.size(1), query_length=T_q, key_length=T_q
            )
            if mask.stride(1) == 0:
                mask = mask[:, :1]
            if update_mask is not None:
                mask = mask & update_mask.to(q.device)[:, None, None, None]
            attn_mask = align_static_chunk_mask(mask, positions, capacity)
        if local_padding:
            if update_mask is not None:
                key_padding_mask = key_padding_mask.bool() & update_mask.to(q.device)[:, None]
            key_padding_mask = align_static_chunk_mask(
                key_padding_mask, positions, capacity
            )
    # Callers can address the populated prefix without knowing cache capacity.
    # Positions outside the supplied absolute mask are blocked.
    if attn_mask is not None and T_q < attn_mask.size(-1) < capacity:
        attn_mask = F.pad(
            attn_mask.bool(), (0, capacity - attn_mask.size(-1)), value=True
        )
    if (
        key_padding_mask is not None
        and T_q < key_padding_mask.size(-1) < capacity
    ):
        key_padding_mask = F.pad(
            key_padding_mask.bool(),
            (0, capacity - key_padding_mask.size(-1)),
            value=True,
        )
    if key_padding_mask is not None and key_padding_mask.shape != (B, capacity):
        raise ValueError(f"key_padding_mask must have shape {(B, capacity)} after cache alignment")
    if lengths is None:
        return attn_mask, key_padding_mask
    if occupied is None:
        static_padding = torch.arange(capacity, device=q.device) >= lengths[:, None]
    else:
        static_padding = ~occupied
    key_padding_mask = (
        static_padding
        if key_padding_mask is None
        else (key_padding_mask.bool() | static_padding)
    )
    return attn_mask, key_padding_mask
