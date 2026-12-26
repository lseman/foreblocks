"""foreblocks.nn.attention.variants.standard.

Dense scaled dot-product attention with production KV-cache support.

Computes softmax(QKᵀ/√d)V over the full sequence. Includes grouped-query
attention (KV-head broadcasting), paged KV-cache decode for incremental
generation with attention-matching compaction. This is the default attention
path — use when no special constraints (sparsity, frequency domain, latency)
apply.

Core API:
- StandardAttentionImpl: full attention with GQA and paged KV-cache decode

"""

import torch

from foreblocks.nn.attention.cache.kv import PagedKVProvider
from foreblocks.nn.attention.preparation.masking import (
    align_cache_masks,
    align_dense_cache_masks,
    normalize_blocked_mask,
)
from foreblocks.nn.attention.variants.base import AttentionOwner


class StandardAttentionImpl:
    def __init__(self, context: AttentionOwner):
        self.context = context

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        layer_state=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        if self._is_decode(layer_state=layer_state, is_causal=is_causal):
            return self.decode(
                query,
                key,
                value,
                attn_mask,
                key_padding_mask,
                is_causal,
                need_weights,
                layer_state=layer_state,
                **kwargs,
            )
        return self.prefill(
            query,
            key,
            value,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            layer_state=layer_state,
            **kwargs,
        )

    def _is_decode(self, *, layer_state, is_causal: bool) -> bool:
        return bool(
            layer_state is not None and not self.context.cross_attention and is_causal
        )

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        layer_state=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        cu_seqlens = kwargs.get("cu_seqlens")
        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
        )
        return self.forward_prepared(
            query, q, k, v, q_start_pos, attn_mask, key_padding_mask,
            is_causal, need_weights, layer_state, cu_seqlens, kwargs.get("max_segment_length"),
        )

    def forward_prepared(
        self, query, q, k, v, q_start_pos, attn_mask, key_padding_mask,
        is_causal, need_weights, layer_state, cu_seqlens=None, max_segment_length=None,
    ):
        """Run dense attention on projections already appended to the cache."""
        B, T_q, _ = query.shape
        # MultiAttention has already aligned physical rows to sequence
        # boundaries. This also covers a packed Softpick kernel fallback.
        if cu_seqlens is not None and cu_seqlens.numel() != B + 1:
            out = self._try_varlen(q, k, v, cu_seqlens, max_segment_length, is_causal)
            if out is not None:
                projected = self.context._finalize_projected_output(out, B, T_q, query=query)
                return projected, None, layer_state
            positions = torch.arange(B * T_q, device=q.device)
            segments = torch.bucketize(positions, cu_seqlens[1:], right=True).view(B, T_q)
            blocked = (segments[:, :, None] != segments[:, None, :]).unsqueeze(1)
            if attn_mask is not None:
                blocked = blocked | normalize_blocked_mask(
                    attn_mask, batch_size=B, num_heads=q.size(1),
                    query_length=T_q, key_length=T_q,
                )
            attn_mask = blocked
        attn_mask, key_padding_mask = align_dense_cache_masks(
            layer_state, q, k, q_start_pos, attn_mask, key_padding_mask
        )
        out, weights = self.context._compute_attention(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            q_start_pos=q_start_pos,
        )
        return (
            self.context._finalize_projected_output(out, B, T_q, query=query),
            weights,
            layer_state,
        )

    def _try_varlen(self, q, k, v, offsets, max_length, is_causal):
        context = self.context
        if (
            not max_length
            or q.dtype not in (torch.float16, torch.bfloat16)
            or q.size(-1) > 256
            or q.size(-1) % 8
            or (context.training and context.dropout_p)
            or context.use_alibi
            or context.use_learned_temp
            or context.use_multiscale_mask
            or context.logit_softcap is not None
        ):
            return None
        try:
            from torch.nn.attention.varlen import varlen_attn
        except ImportError:
            return None

        offsets = offsets.to(torch.int32)
        packed = [tensor.transpose(1, 2).flatten(0, 1) for tensor in (q, k, v)]
        try:
            out = varlen_attn(
                *packed, offsets, offsets, max_length, max_length,
                scale=context.scale,
                window_size=(-1, 0 if is_causal and not context.cross_attention else -1),
                enable_gqa=q.size(1) != k.size(1),
            )
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError, TypeError):
            # PyTorch builds and devices differ in supported FlashAttention kernels.
            return None
        out = out.reshape(q.size(0), q.size(2), q.size(1), v.size(-1)).transpose(1, 2)
        return context._apply_gated_attention(context._apply_subquery_norm(out))

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        layer_state=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        return self._decode_impl(
            query,
            key,
            value,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            layer_state=layer_state,
            **kwargs,
        )

    def _decode_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        layer_state=None,
        **_,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        has_static_cache = bool(
            isinstance(layer_state, dict) and "static_cache" in layer_state
        )
        use_paged_decode = (
            self.context.use_paged_cache
            and (layer_state is not None)
            and (not self.context.cross_attention)
            and is_causal
            and not has_static_cache
        )

        if use_paged_decode:
            q, k, v, kv_latent, provider, q_start_pos = (
                self.context._prepare_qkv_with_provider(
                    query,
                    key,
                    value,
                    layer_state,
                    force_paged=True,
                )
            )
            if not isinstance(provider, PagedKVProvider):
                raise RuntimeError("Expected PagedKVProvider in paged decode mode.")
            cache = provider.cache
            inspect_layout = (
                need_weights or attn_mask is not None or key_padding_mask is not None
            )
            cache_is_compacted = inspect_layout and bool(
                torch.any(cache.seq_len != cache.logical_seq_len).item()
            )

            if need_weights and (self.context.use_attention_matching_compaction or cache_is_compacted):
                raise RuntimeError(
                    "attention-matching KV compaction does not support need_weights=True."
                )

            has_masks = attn_mask is not None or key_padding_mask is not None
            if cache_is_compacted and has_masks:
                raise RuntimeError(
                    "attention-matching KV compaction does not support external attention masks."
                )

            # Validate against the proposed append before allocating pages or
            # advancing any row. A rejected mask can then be corrected and retried.
            attn_mask_norm = key_padding_mask_norm = None
            if has_masks or need_weights:
                increment = T_k
                if provider.update_mask is not None:
                    increment = provider.update_mask.to(device=q.device, dtype=torch.bool) * T_k
                next_lengths = cache.seq_len + increment
                total_k = int(next_lengths.max().item()) if next_lengths.numel() else 0
                attn_mask, key_padding_mask_norm = align_cache_masks(
                    q, total_k, next_lengths, q_start_pos, provider.update_mask,
                    attn_mask, key_padding_mask,
                )
                if attn_mask is not None:
                    attn_mask_norm = self.context._normalize_attn_mask(
                        attn_mask, B=B, H=self.context.n_heads, T_q=T_q, T_k=total_k
                    ).to(q.device)

            if need_weights:
                k, v = provider.get_kv(k, v, kv_latent=kv_latent)
                if cache.use_latent_cache:
                    k = self.context._restore_latent_keys(k)
                out, weights = self.context._compute_attention(
                    q, k, v, attn_mask_norm, key_padding_mask_norm,
                    is_causal, need_weights, q_start_pos=q_start_pos,
                )
                return (
                    self.context._finalize_projected_output(out, B, T_q, query=query),
                    weights,
                    layer_state,
                )

            if T_k > 0:
                provider.append_batch(k, v, kv_latent)
            if not has_masks:
                total_k = cache.max_seq_len()
            owner = self.context
            out_bhqd = None
            if (
                not owner.use_multiscale_mask
                and q.is_cuda
                and not cache.use_latent_cache
                and not torch.is_grad_enabled()
                and attn_mask_norm is None
                and key_padding_mask_norm is None
                and (not self.context.training)
            ):
                try:
                    out_bhqd = self.context._triton_paged_decode(
                        q,
                        cache,
                        self.context.n_rep,
                        self.context.scale,
                        q_start_pos=q_start_pos,
                        temperature=owner.temperature,
                        softcap=owner.logit_softcap,
                        alibi_slopes=owner.alibi_bias.slopes
                        if owner.use_alibi
                        else None,
                    )
                except Exception:
                    out_bhqd = None
            compact = T_k > 0 and self.context._can_apply_attention_matching_compaction(
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                cache=cache,
                t_new=T_k,
            )
            transform_scores = None
            score_features = (
                owner.logit_softcap is not None
                or owner.use_learned_temp
                or owner.use_alibi
                or owner.use_multiscale_mask
            )
            if score_features and (out_bhqd is None or compact):
                multiscale = (
                    owner._create_multiscale_mask(
                        T_q,
                        cache.max_logical_seq_len(),
                        q.device,
                        is_causal=True,
                        query_offset=q_start_pos,
                    )
                    if owner.use_multiscale_mask
                    else None
                )
                query_positions = q_start_pos[:, None] + torch.arange(
                    T_q, device=q.device
                )

                def transform_scores(scores, b, positions):
                    scores = owner._apply_learned_temperature(scores.unsqueeze(0))
                    scores = owner._apply_logit_softcap(scores).squeeze(0)
                    if owner.use_alibi:
                        distance = (
                            query_positions[b, -scores.size(1) :, None] - positions
                        ).abs()
                        scores = scores - owner.alibi_bias.slopes[0] * distance
                    if multiscale is not None:
                        scores = scores.masked_fill(
                            ~multiscale[b, -scores.size(1) :, positions], -torch.inf
                        )
                    return scores

            if out_bhqd is None:
                out_bhqd = self.context._paged_stream_decode(
                    q_bhtd=q,
                    cache=cache,
                    kv_repeat=self.context.n_rep,
                    scale=self.context.scale,
                    dropout_p=self.context.dropout_p,
                    training=self.context.training,
                    is_causal=is_causal and not self.context.cross_attention,
                    q_start_pos=q_start_pos,
                    attn_mask=attn_mask_norm,
                    key_padding_mask=key_padding_mask_norm,
                    mla_k_up_proj=self.context.k_up_proj,
                    mla_v_up_proj=self.context.v_up_proj,
                    restore_latent_keys=self.context._restore_latent_keys,
                    transform_scores=transform_scores,
                )
            # Current queries must read the cache before later queries can influence compaction.
            if compact:
                self.context._maybe_compact_paged_cache(
                    cache=cache,
                    update_mask=provider.update_mask,
                    transform_scores=transform_scores,
                    q=q,
                    q_start_pos=q_start_pos,
                    t_new=T_k,
                )
            out_bhqd = self.context._apply_subquery_norm(out_bhqd)
            out_bhqd = self.context._apply_gated_attention(out_bhqd)
            return (
                self.context._finalize_projected_output(out_bhqd, B, T_q, query=query),
                None,
                layer_state,
            )

        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
        )
        return self.forward_prepared(
            query, q, k, v, q_start_pos, attn_mask, key_padding_mask,
            is_causal, need_weights, layer_state,
        )
