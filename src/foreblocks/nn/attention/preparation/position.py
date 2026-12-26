"""Position-encoding preparation for attention inputs.

Composable positional transform pipeline for Q/K tensors.

Registers named transform functions (RoPE, SyPE, or custom transforms) that are
applied sequentially to query and key tensors before attention computation.
Use to attach positional encoding transforms to a parent attention module.

Core API:
- PositionEncodingApplier: named-transform pipeline for Q/K positional encodings

"""

import torch

from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import triton_apply_rope, triton_apply_rope_pair


def build_rotary_embedding(
    dim: int, position: AttentionPositionConfig, *, device: torch.device | None = None
):
    """Use the same scaling and context settings for dense and linear attention."""
    from foreblocks.nn.embeddings.rotary import RotaryEmbedding

    return RotaryEmbedding(
        dim,
        base=position.rope_base,
        scale_base=position.xpos_scale_base,
        scaling_type=position.rope_scaling_type,
        scaling_factor=position.rope_scaling_factor,
        original_context_length=position.rope_original_context_length,
        device=device,
    )


class PositionEncodingApplier:
    def __init__(self):
        self._transforms = []

    def add_transform(self, name: str, fn) -> None:
        self._transforms.append((str(name), fn))

    def apply(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        **context,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for _, transform in self._transforms:
            q, k = transform(q, k, context)
        return q, k


class _AttentionPositions:
    """Positional transforms using the attention owner's registered modules."""

    def _build_position_encoding_applier(self) -> PositionEncodingApplier:
        applier = PositionEncodingApplier()
        applier.add_transform("rope", self._rope_position_transform)
        applier.add_transform("sype", self._sype_position_transform)
        # ALiBi is applied in _compute_attention, not here
        return applier

    def register_position_transform(self, name: str, fn) -> None:
        self.position_encoding_applier.add_transform(name, fn)
        self._cache_prepared_keys = True

    def _restore_latent_keys(self, keys, positions=None):
        """Reapply key-local transforms after unpacking cached MLA latents."""
        if self.qk_norm:
            keys = (
                self.k_norm(keys)
                if self.k_norm is not None
                else torch.nn.functional.normalize(keys, dim=-1)
            )
        if not self.use_rotary:
            return keys
        from foreblocks.nn.embeddings.rotary import apply_rotary_emb_torch

        # The Q/K pipeline has already extended these tables through the newest
        # query position. A paged block carries its absolute key positions.
        rope = self.rotary_emb
        cos, sin = (
            (rope._cos_cached, rope._sin_cached)
            if rope.scale is None
            else (rope._cos_k_cached, rope._sin_k_cached)
        )
        if positions is None:
            cos, sin = cos[: keys.size(-2)], sin[: keys.size(-2)]
        else:
            cos, sin = cos[positions], sin[positions]
        return apply_rotary_emb_torch(
            keys.transpose(-3, -2), cos, sin, rope.interleaved
        ).transpose(-3, -2)

    def _rope_position_transform(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        context: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (self.use_rotary and self.rotary_emb is not None):
            return q, k
        seqlen_offset = context.get("seqlen_offset", 0)
        layer_state = context.get("layer_state")
        cache = layer_state.get("static_cache") if layer_state is not None else None
        table_length = None
        if cache is not None and self.rotary_emb.scale is None:
            table_length = cache.max_cache_len
        xpos_center = None
        if layer_state is not None and self.rotary_emb.scale is not None:
            # Stored keys retain the scale used at insertion across decode steps.
            xpos_center = layer_state.setdefault("xpos_center", k.size(-2) // 2)
        return self._apply_rope(
            q, k, seqlen_offset=seqlen_offset, table_length=table_length, xpos_center=xpos_center
        )

    def _sype_position_transform(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        context: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_sype:
            return q, k
        query = context.get("query")
        key = context.get("key")
        layer_state = context.get("layer_state")
        if query is None or key is None:
            return q, k
        if query.shape[1] != key.shape[1]:
            return q, k
        tau = self.sype_warp(query)
        if layer_state is not None:
            prev_tau = layer_state.get("sype_tau")
            if prev_tau is not None:
                prev_tau = prev_tau.to(device=tau.device, dtype=tau.dtype)
                if prev_tau.dim() == 0:
                    prev_tau = prev_tau.view(1)
                if prev_tau.dim() != 1 or prev_tau.shape[0] != tau.shape[0]:
                    raise ValueError(
                        f"sype_tau state must be [B], got {tuple(prev_tau.shape)} for batch {tau.shape[0]}"
                    )
                tau = tau + prev_tau.unsqueeze(1)
            layer_state["sype_tau"] = tau[:, -1].detach()
        return self.sype_rotator.rotate_qk(q, k, tau)

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seqlen_offset=0,
        table_length=None,
        xpos_center=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from foreblocks.nn.embeddings.rotary import (
            apply_rotary_emb,  # keep as-is for API compatibility
        )

        span = max(q.size(-2), k.size(-2))
        if table_length is not None:
            max_len = table_length
        elif isinstance(seqlen_offset, int):
            max_len = span + seqlen_offset
        else:
            # Rank-two positions already specify each token individually.
            extent = 1 if seqlen_offset.ndim == 2 else span
            max_len = extent + int(seqlen_offset.max().item()) if seqlen_offset.numel() else span

        # Update cached cos/sin up to max_len
        self.rotary_emb._update_cos_sin_cache(
            max_len,
            grow=table_length is None,
            xpos_center=xpos_center,
            device=q.device,
            dtype=q.dtype,
        )

        cos_q, sin_q = self.rotary_emb._cos_cached, self.rotary_emb._sin_cached
        if getattr(self.rotary_emb, "scale", None) is None:
            cos_k, sin_k = cos_q, sin_q
        else:
            cos_k, sin_k = self.rotary_emb._cos_k_cached, self.rotary_emb._sin_k_cached

        if isinstance(seqlen_offset, torch.Tensor) and seqlen_offset.ndim == 2:
            from foreblocks.nn.embeddings.rotary import apply_rotary_emb_torch

            # StaticKVCache.update validates writes before committing them.
            idx = seqlen_offset.clamp(0, max_len - 1)
            return (
                apply_rotary_emb_torch(q.transpose(1, 2), cos_q[idx], sin_q[idx],
                                       self.rotary_emb.interleaved).transpose(1, 2),
                apply_rotary_emb_torch(k.transpose(1, 2), cos_k[idx], sin_k[idx],
                                       self.rotary_emb.interleaved).transpose(1, 2),
            )

        use_triton_rope = (
            q.is_cuda
            and k.is_cuda
            and cos_q.dim() == 2
            and sin_q.dim() == 2
            and cos_k.dim() == 2
            and sin_k.dim() == 2
        )
        if use_triton_rope:
            try:
                if cos_k is cos_q and sin_k is sin_q:
                    q_tr, k_tr = triton_apply_rope(
                        q,
                        k,
                        cos_q,
                        sin_q,
                        seqlen_offset=seqlen_offset,
                        interleaved=self.rotary_emb.interleaved,
                    )
                else:
                    # Scaled RoPE: different cos/sin for k. Use the dedicated
                    # pair function so each tensor is processed with only its
                    # own cos/sin tables (no wasted work processing both).
                    q_tr, k_tr = triton_apply_rope_pair(
                        q,
                        k,
                        cos_q,
                        sin_q,
                        cos_k,
                        sin_k,
                        seqlen_offset=seqlen_offset,
                        interleaved=self.rotary_emb.interleaved,
                    )
                return q_tr, k_tr
            except Exception:
                pass

        # Only the fallback needs layout conversion; the native kernel reads
        # projection views directly through their strides.
        q_bt_hd = q.transpose(1, 2).contiguous()
        k_bt_hd = k.transpose(1, 2).contiguous()
        q_bt_hd = apply_rotary_emb(
            q_bt_hd,
            cos_q,
            sin_q,
            interleaved=self.rotary_emb.interleaved,
            seqlen_offsets=seqlen_offset,
            inplace=False,
        )
        k_bt_hd = apply_rotary_emb(
            k_bt_hd,
            cos_k,
            sin_k,
            interleaved=self.rotary_emb.interleaved,
            seqlen_offsets=seqlen_offset,
            inplace=False,
        )

        # Back to [B, H, T, D]
        return (
            q_bt_hd.transpose(1, 2).contiguous(),
            k_bt_hd.transpose(1, 2).contiguous(),
        )
