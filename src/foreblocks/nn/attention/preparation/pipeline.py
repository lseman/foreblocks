"""Projection, normalization, position, and cache preparation pipeline."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .masking import packed_layout


class QKVPipeline:
    def __init__(self, attention) -> None:
        self.attention = attention

    def prepare_packed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        offsets: torch.Tensor,
        padding: torch.Tensor | None,
        *,
        cached: bool,
        masked: bool,
        need_weights: bool,
    ):
        """Align packed inputs before projection and identify usable SDPA paths."""
        batch, length, _ = query.shape
        if cached or any(t.shape[:2] != (batch, length) for t in (key, value)):
            raise ValueError(
                "packed attention requires equal-length uncached queries and keys"
            )
        if (
            offsets.ndim != 1
            or offsets.numel() < 2
            or offsets.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "cu_seqlens must be a one-dimensional integer offset tensor"
            )
        if padding is not None and padding.shape != (batch, length):
            raise ValueError(
                "packed padding mask must match the input batch and token axes"
            )

        longest, aligned = packed_layout(offsets, batch, length)
        segments = offsets.numel() - 1
        standard = self.attention.attention_type == "standard"
        simple = standard and not masked and not need_weights
        if (
            simple
            and segments != batch
            and longest > 0
            and segments * longest == batch * length
        ):
            # Equal segments can use ordinary batched attention.
            layout = (segments, longest)
        elif not aligned:
            # Logical sequences cross physical rows. Preserve one token axis.
            layout = (1, batch * length)
        else:
            layout = (batch, length)

        if layout != (batch, length):
            query, key, value = (
                t.reshape(*layout, t.size(-1)) for t in (query, key, value)
            )
            if padding is not None:
                padding = padding.reshape(layout)
        options = {}
        if (
            simple
            and query.is_cuda
            and padding is None
            and self.attention.attn_implementation in ("sdpa", "auto")
        ):
            options["max_segment_length"] = longest
        options["cu_seqlens"] = (
            None
            if standard and segments == layout[0]
            else offsets.to(query.device).contiguous()
        )
        return query, key, value, padding, options

    def prepare(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_state,
        *,
        force_paged: bool | None = None,
    ):
        attn = self.attention
        batch_size = query.size(0)
        q, k, v, kv_latent = attn.qkv_projector.project(query, key, value)
        provider = attn.cache_selector.select(
            layer_state,
            batch_size=batch_size,
            device=q.device,
            dtype=q.dtype,
            force_paged=force_paged,
        )
        start_positions = None
        # Uncached attention starts at zero; a tensor offset would needlessly
        # disable SDPA and add position allocations on every full forward.
        if not attn.cross_attention and layer_state is not None:
            start_positions = provider.get_start_positions(batch_size, q.device)
            explicit = layer_state.get("cache_position")
            if (
                layer_state.get("static_cache") is not None
                and explicit is not None
                and query.size(1) > 1
            ):
                start_positions = explicit.to(device=q.device, dtype=torch.long)
                if start_positions.ndim == 1:
                    start_positions = start_positions.expand(batch_size, -1)
                if start_positions.shape != (batch_size, query.size(1)):
                    raise ValueError("cache_position must have shape [T] or [B, T]")
                active = layer_state.get("cache_update_mask")
                if active is not None:
                    start_positions = start_positions.masked_fill(
                        ~active.to(q.device).bool()[:, None], 0
                    )

        if attn.qk_norm:
            if attn.q_norm is not None:
                q, k = attn.q_norm(q), attn.k_norm(k)
            else:
                q = F.normalize(q, p=2.0, dim=-1)
                k = F.normalize(k, p=2.0, dim=-1)

        q, k = attn.position_encoding_applier.apply(
            q,
            k,
            query=query,
            key=key,
            layer_state=layer_state,
            seqlen_offset=start_positions if start_positions is not None else 0,
        )
        return q, k, v, kv_latent, provider, start_positions


__all__ = ["QKVPipeline"]
