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

from foreblocks.nn.attention.cache.kv import PagedKVProvider, StaticKVCache
from foreblocks.nn.attention.preparation.masking import align_static_chunk_mask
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
        del kwargs
        B, T_q, _ = query.shape
        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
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

            if need_weights:
                if self.context.use_attention_matching_compaction or cache_is_compacted:
                    raise RuntimeError(
                        "attention-matching KV compaction does not support need_weights=True."
                    )
                k, v = provider.get_kv(k, v, kv_latent=kv_latent)
                if cache.use_latent_cache:
                    k = self.context._restore_latent_keys(k)
                T_k_full = k.size(2)
                cache_kpad = (
                    torch.arange(T_k_full, device=q.device)
                    .view(1, T_k_full)
                    .ge(cache.logical_seq_len.view(B, 1))
                )
                if key_padding_mask is not None:
                    key_padding_mask_full = key_padding_mask.bool()
                    if key_padding_mask_full.ndim != 2:
                        raise ValueError(
                            "key_padding_mask must be [B, T_k_total] for paged decode"
                        )
                    if key_padding_mask_full.shape[0] != B:
                        raise ValueError(
                            f"key_padding_mask batch dim {key_padding_mask_full.shape[0]} != B={B}"
                        )
                    if key_padding_mask_full.shape[1] != T_k_full:
                        raise ValueError(
                            f"key_padding_mask length {key_padding_mask_full.shape[1]} != total cached length {T_k_full}"
                        )
                    key_padding_mask_full = key_padding_mask_full | cache_kpad
                else:
                    key_padding_mask_full = cache_kpad

                out, weights = self.context._compute_attention(
                    q,
                    k,
                    v,
                    attn_mask,
                    key_padding_mask_full,
                    is_causal,
                    need_weights,
                    q_start_pos=q_start_pos,
                )
                return (
                    self.context._finalize_projected_output(out, B, T_q, query=query),
                    weights,
                    layer_state,
                )

            if T_k > 0:
                provider.append_batch(k, v, kv_latent)

            total_k = cache.max_seq_len()
            if cache_is_compacted and (
                attn_mask is not None or key_padding_mask is not None
            ):
                raise RuntimeError(
                    "attention-matching KV compaction does not support external attention masks."
                )
            attn_mask_norm = None
            if attn_mask is not None:
                attn_mask_norm = self.context._normalize_attn_mask(
                    attn_mask,
                    B=B,
                    H=self.context.n_heads,
                    T_q=T_q,
                    T_k=total_k,
                )
            key_padding_mask_norm = None
            if key_padding_mask is not None:
                key_padding_mask_norm = key_padding_mask.bool()
                if key_padding_mask_norm.ndim != 2:
                    raise ValueError(
                        "key_padding_mask must be [B, T_k_total] for paged decode"
                    )
                if key_padding_mask_norm.shape[0] != B:
                    raise ValueError(
                        f"key_padding_mask batch dim {key_padding_mask_norm.shape[0]} != B={B}"
                    )
                if key_padding_mask_norm.shape[1] != total_k:
                    raise ValueError(
                        f"key_padding_mask length {key_padding_mask_norm.shape[1]} != total cached length {total_k}"
                    )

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
        static_cache = (
            layer_state.get("static_cache") if isinstance(layer_state, dict) else None
        )
        if isinstance(static_cache, StaticKVCache):
            capacity = k.size(2)
            local_attention = attn_mask is not None and attn_mask.size(-1) == T_q
            local_padding = key_padding_mask is not None and key_padding_mask.shape == (
                B,
                T_q,
            )
            if capacity != T_q and (local_attention or local_padding):
                positions = q_start_pos[:, None] + torch.arange(T_q, device=q.device)
                if local_attention:
                    mask = self.context._normalize_attn_mask(
                        attn_mask, B, q.size(1), T_q, T_q
                    )
                    if mask.stride(1) == 0:
                        mask = mask[:, :1]
                    attn_mask = align_static_chunk_mask(mask, positions, capacity)
                if local_padding:
                    key_padding_mask = align_static_chunk_mask(
                        key_padding_mask, positions, capacity
                    )
            static_padding = torch.arange(
                k.size(2), device=k.device, dtype=torch.long
            ).view(1, -1) >= static_cache.lengths.view(B, 1)
            key_padding_mask = (
                static_padding
                if key_padding_mask is None
                else (key_padding_mask.bool() | static_padding)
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
