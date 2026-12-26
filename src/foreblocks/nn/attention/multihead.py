"""Configured attention construction and forward orchestration.

MultiAttention composes QKV preparation, position transforms, cache providers,
registered algorithm variants, and kernel dispatch. Private mixins keep feature
initialization, positional transforms, and cache coordination beside their
implementations while registering parameters on this module for checkpoint
compatibility. Concrete algorithms live under variants/ and algorithms/.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.cache.decode_stream import (
    paged_stream_decode_standard,
)
from foreblocks.nn.attention.cache.kv import (
    KVProvider,
)
from foreblocks.nn.attention.cache.runtime import _AttentionCache
from foreblocks.nn.attention.cache.selection import AttentionCacheSelector
from foreblocks.nn.attention.config import AttentionConfig
from foreblocks.nn.attention.construction import (
    configure_attention,
    initialize_modules,
    print_config,
)
from foreblocks.nn.attention.execution.backends import (
    _get_available_backends,
)
from foreblocks.nn.attention.execution.dispatch import AttentionKernelDispatcher
from foreblocks.nn.attention.features import _AttentionFeatures
from foreblocks.nn.attention.preparation.masking import (
    AttentionMaskProcessor,
    validate_cache_masks,
)
from foreblocks.nn.attention.preparation.pipeline import QKVPipeline
from foreblocks.nn.attention.preparation.position import _AttentionPositions
from foreblocks.nn.attention.preparation.projections import QKVProjector
from foreblocks.nn.attention.variants.base import (
    AttentionImpl,
    AttentionOwner,
    MultiAttentionOwner,
)
from foreblocks.nn.attention.variants.registry import (
    ATTENTION_VARIANTS,
    BACKEND_DISCOVERY_VARIANTS,
    PROJECTED_VARIANTS,
)
from foreblocks.nn.attention.variants.standard import StandardAttentionImpl
from foreblocks.ops.attention import (
    triton_paged_decode,
)


# ─────────────────────────────────────────────────────────────────────────────
# MultiAttention (with paged cache support)
# ─────────────────────────────────────────────────────────────────────────────
class MultiAttention(
    _AttentionFeatures, _AttentionPositions, _AttentionCache, nn.Module
):
    last_attn_weights: torch.Tensor | None

    # --------------------------------------------------------------------- #
    # Init
    # --------------------------------------------------------------------- #
    def __init__(self, config: AttentionConfig):
        super().__init__()

        cache = config.cache
        variant = config.variant
        features = config.features
        configure_attention(self, config)
        self._init_attention_features(features)
        initialize_modules(self, config)
        self._cache_prepared_keys = self.use_sype
        self.position_encoding_applier = self._build_position_encoding_applier()
        self._paged_stream_decode = paged_stream_decode_standard
        self._triton_paged_decode = triton_paged_decode
        self.context: AttentionOwner = MultiAttentionOwner(self)
        self._fallback_standard = StandardAttentionImpl(self.context)
        self.impl: AttentionImpl = self._create_impl()

        # Backends
        self.backends = (
            _get_available_backends()
            if variant.name in BACKEND_DISCOVERY_VARIANTS
            else {}
        )

        # Paged cache options
        self.use_paged_cache = cache.use_paged_cache
        self.cache_block_size = cache.block_size
        self.max_cache_blocks = cache.max_blocks
        self.cache_selector = AttentionCacheSelector(self)
        self.qkv_pipeline = QKVPipeline(self)
        self.qkv_projector = QKVProjector(self)
        self.mask_processor = AttentionMaskProcessor()
        self.kernel_dispatcher = AttentionKernelDispatcher(self)

        self._init_gated_attention(features)

        if features.verbose_init:
            print_config(self)

    def _create_impl(self) -> AttentionImpl:
        return ATTENTION_VARIANTS.create(self.attention_type, self.context)

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        need_weights: bool = False,
        layer_state: dict[str, torch.Tensor] | None = None,
        cu_seqlens: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor] | None]:
        key = key if key is not None else query
        value = value if value is not None else key

        if (
            layer_state is not None
            and not self.cross_attention
            and (attn_mask is not None or key_padding_mask is not None)
            and self.attention_type in PROJECTED_VARIANTS
        ):
            validate_cache_masks(
                layer_state,
                query,
                key.size(1),
                self.n_heads,
                self.use_paged_cache,
                attn_mask,
                key_padding_mask,
            )

        need_weights = need_weights or self.output_attentions
        original_shape = query.shape
        packed_options = {"cu_seqlens": cu_seqlens}
        if cu_seqlens is not None and self.attention_type in ("standard", "softpick"):
            query, key, value, key_padding_mask, packed_options = (
                self.qkv_pipeline.prepare_packed(
                    query,
                    key,
                    value,
                    cu_seqlens,
                    key_padding_mask,
                    cached=layer_state is not None,
                    masked=attn_mask is not None,
                    need_weights=need_weights,
                )
            )

        result = self.impl.forward(
            query,
            key,
            value,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            layer_state=layer_state,
            **packed_options,
        )
        self.last_attn_weights = result[1]
        if query.shape != original_shape:
            return result[0].reshape(original_shape), result[1], result[2]
        return result

    def reset_cache(self):
        for attr_name in ["freq_attention", "dwt_attention"]:
            attn = getattr(self, attr_name, None)
            if attn is not None and hasattr(attn, "cache"):
                attn.cache.clear()

    # --------------------------------------------------------------------- #
    # Small utilities
    # --------------------------------------------------------------------- #
    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        return x.repeat_interleave(self.n_rep, dim=1)

    def _finalize_projected_output(
        self,
        out_bhtd: torch.Tensor,
        B: int,
        T_q: int,
        query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_gated_attention and self.gated_attn_mode == "query_head":
            if query is None:
                raise ValueError("query_head gate requires query hidden states")
            gate = self.gate_proj(query).sigmoid().transpose(1, 2).unsqueeze(-1)
            out_bhtd = out_bhtd * gate
        # Apply head importance mask (before merging heads)
        out_bhtd = self._apply_head_importance_mask(out_bhtd)

        out = out_bhtd.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        out = self.dropout(out)
        # Apply normalization before output projection (LeLA-style)
        out = self._apply_normalized_attn_out(out)
        return self.out_proj(out)

    def _create_sliding_window_mask(
        self,
        T_q: int,
        T_k: int,
        device: torch.device,
        is_causal: bool = True,
        q_start_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.mask_processor.sliding_window(
            T_q,
            T_k,
            window_size=self.window_size,
            device=device,
            is_causal=is_causal,
            q_start_pos=q_start_pos,
        )

    def _apply_masks(
        self,
        scores: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.mask_processor.apply(scores, attn_mask, key_padding_mask)

    def _normalize_attn_mask(
        self,
        attn_mask: torch.Tensor,
        B: int,
        H: int,
        T_q: int,
        T_k: int,
    ) -> torch.Tensor:
        return self.mask_processor.normalize(
            attn_mask,
            batch_size=B,
            num_heads=H,
            query_length=T_q,
            key_length=T_k,
        )

    def _slice_attn_mask(
        self,
        attn_mask: torch.Tensor | None,
        B: int,
        H: int,
        q_start: int,
        q_end: int,
        k_start: int,
        k_end: int,
        T_q_full: int,
        T_k_full: int,
    ) -> torch.Tensor | None:
        return self.mask_processor.slice(
            attn_mask,
            batch_size=B,
            num_heads=H,
            query_slice=slice(q_start, q_end),
            key_slice=slice(k_start, k_end),
            query_length=T_q_full,
            key_length=T_k_full,
        )

    def _dropout_weights(self, w: torch.Tensor) -> torch.Tensor:
        if self.training and self.dropout_p > 0:
            return F.dropout(w, p=self.dropout_p, training=True)
        return w

    # --------------------------------------------------------------------- #
    # QKV processing (non-paged + paged gather compatibility)
    # --------------------------------------------------------------------- #
    def _prepare_qkv_with_provider(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_state: dict | None,
        *,
        force_paged: bool | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        KVProvider,
        torch.Tensor | None,
    ]:
        return self.qkv_pipeline.prepare(
            query, key, value, layer_state, force_paged=force_paged
        )

    def _prepare_qkv_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_state: dict | None,
        *,
        force_paged: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        q, k, v, kv_latent, provider, q_start_pos = self._prepare_qkv_with_provider(
            query,
            key,
            value,
            layer_state,
            force_paged=force_paged,
        )

        if not self.cross_attention and layer_state is not None:
            k, v = provider.get_kv(k, v, kv_latent=kv_latent)
            if kv_latent is not None and getattr(provider, "use_mla", False):
                k = self._restore_latent_keys(k)

        return q, k, v, q_start_pos

    def _compute_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        q_start_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.kernel_dispatcher.compute(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            q_start_pos,
        )
