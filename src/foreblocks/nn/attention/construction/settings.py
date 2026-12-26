"""Resolve grouped attention settings before allocating projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from foreblocks.nn.attention.cache.compaction import AttentionMatchingCompactor
from foreblocks.nn.attention.config import AttentionConfig, resolve_kv_heads
from foreblocks.nn.attention.execution.backends import ATTENTION_BACKENDS

if TYPE_CHECKING:
    from foreblocks.nn.attention.multihead import MultiAttention


def configure_attention(module: MultiAttention, config: AttentionConfig) -> None:
    shape, variant = config.shape, config.variant
    # Basic dims
    if shape.n_heads <= 0 or shape.d_model % shape.n_heads:
        raise ValueError("n_heads must be positive and divide d_model")
    module.d_model = shape.d_model
    module.n_heads = shape.n_heads
    module.head_dim = shape.d_model // shape.n_heads
    module.attention_type = variant.name
    module.output_attentions = False
    module.last_attn_weights = None
    module.attn_implementation = str(variant.backend).lower()
    ATTENTION_BACKENDS.validate(module.attn_implementation)
    module.cross_attention = shape.cross_attention

    _configure_kv(module, config)
    _configure_variant(module, config)


def _configure_kv(module: MultiAttention, config: AttentionConfig) -> None:
    shape, cache = config.shape, config.cache
    # GQA/MQA
    module.n_kv_heads, module.n_rep = resolve_kv_heads(shape.n_heads, shape.n_kv_heads)
    module.kv_dim = module.n_kv_heads * module.head_dim
    module.use_mla = bool(cache.use_mla)
    default_latent = max(32, module.kv_dim // 4)
    module.kv_latent_dim = (
        int(cache.kv_latent_dim)
        if cache.kv_latent_dim is not None
        else int(default_latent)
    )
    module.use_attention_matching_compaction = bool(cache.attention_matching)
    if module.use_attention_matching_compaction and module.use_mla:
        raise ValueError(
            "attention-matching KV compaction currently requires use_mla=False"
        )
    module.attention_matching_keep_ratio = float(cache.matching_keep_ratio)
    module.attention_matching_trigger_len = int(cache.matching_trigger_len)
    module.attention_matching_min_keep = int(cache.matching_min_keep)
    module.attention_matching_query_budget = int(cache.matching_query_budget)
    module.attention_matching_force_single_step = bool(cache.matching_force_single_step)
    if not (0.0 < module.attention_matching_keep_ratio <= 1.0):
        raise ValueError("attention_matching_keep_ratio must be in (0, 1]")
    if module.attention_matching_min_keep <= 0:
        raise ValueError("attention_matching_min_keep must be > 0")
    if module.attention_matching_query_budget <= 0:
        raise ValueError("attention_matching_query_budget must be > 0")
    module.attention_matching_compactor = (
        AttentionMatchingCompactor(
            keep_ratio=module.attention_matching_keep_ratio,
            trigger_len=module.attention_matching_trigger_len,
            min_keep=module.attention_matching_min_keep,
            query_budget=module.attention_matching_query_budget,
            force_single_step=module.attention_matching_force_single_step,
        )
        if module.use_attention_matching_compaction
        else None
    )


def _configure_variant(module: MultiAttention, config: AttentionConfig) -> None:
    variant, cache = config.variant, config.cache
    # Attention hyper-parameters
    module.dropout_p = config.shape.dropout
    module.scale = module.head_dim**-0.5
    module.prob_sparse_factor = variant.probability_factor
    module.window_size = variant.window_size
    module.chunk_size = variant.chunk_size
    module.attention_dilation = int(variant.dilation)
    module.dilated_window_size = (
        int(variant.dilated_window_size)
        if variant.dilated_window_size is not None
        else int(variant.window_size) * max(1, module.attention_dilation)
    )
    module.use_flash_sliding = variant.use_flash_sliding

    module.softpick_chunk_size = variant.softpick_chunk_size
    module.nsa_block_size = (
        int(variant.nsa_block_size)
        if variant.nsa_block_size is not None
        else int(cache.block_size)
    )
    module.nsa_topk_ratio = (
        float(variant.nsa_topk_ratio)
        if variant.nsa_topk_ratio is not None
        else float(variant.probability_factor)
    )
    module.moba_block_size = (
        int(variant.moba_block_size)
        if variant.moba_block_size is not None
        else int(variant.chunk_size)
    )
    module.moba_topk = int(variant.moba_topk)
    if module.moba_block_size <= 0:
        raise ValueError("moba_block_size must be > 0")
    if module.moba_topk <= 0:
        raise ValueError("moba_topk must be > 0")
    if module.attention_dilation <= 0:
        raise ValueError("attention_dilation must be > 0")
    if module.dilated_window_size <= 0:
        raise ValueError("dilated_window_size must be > 0")


def print_config(module: MultiAttention) -> None:
    gqa_info = (
        f"GQA({module.n_heads}q/{module.n_kv_heads}kv)" if module.n_rep > 1 else "MHA"
    )
    sota_features = []
    if module.logit_softcap is not None:
        sota_features.append(f"softcap={module.logit_softcap}")
    if module.use_learned_temp:
        sota_features.append("learned_temp")
    if module.use_subquery_norm:
        sota_features.append(f"subquery_norm({module.subquery_norm_mode})")
    if module.use_multiscale_mask:
        sota_features.append(f"multiscale(w={module.multiscale_window_ratio:.2f})")
    if module.use_normalized_attn_out:
        sota_features.append(f"norm_attn({module.norm_attn_type})")
    if module.use_head_importance:
        sota_features.append(f"head_pruning(s={module.head_importance_sparsity:.2f})")
    sota_str = ", ".join(sota_features) if sota_features else "none"
    print(
        f"[MultiAttention] {gqa_info}, type={module.attention_type}, "
        f"backends={module.backends}, rotary={module.use_rotary}, "
        f"paged_cache={module.use_paged_cache}, "
        f"mla={module.use_mla}(latent={module.kv_latent_dim}), "
        f"attn_match_compact={module.use_attention_matching_compaction}, "
        f"qk_norm={module.qk_norm}({module.qk_norm_type}), "
        f"sota=[{sota_str}]"
    )
