"""Translate flat transformer options to the grouped attention configuration."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any

from foreblocks.nn.attention.config import (
    AttentionCacheConfig,
    AttentionConfig,
    AttentionFeatureConfig,
    AttentionPositionConfig,
    AttentionShapeConfig,
    AttentionVariantConfig,
)

if TYPE_CHECKING:
    from .config import TransformerConfig


# Advanced attention settings accepted through ``attention_options``: every
# field of the nested attention groups that has no flat config field.
_ATTENTION_OPTION_GROUPS: dict[str, type] = {
    "cache": AttentionCacheConfig,
    "variant": AttentionVariantConfig,
    "features": AttentionFeatureConfig,
}
_FLAT_ATTENTION_FIELDS = {
    "name",
    "backend",
    "frequency_modes",
    "use_swiglu",
    "use_paged_cache",
}
ATTENTION_OPTIONS: dict[str, str] = {
    item.name: group
    for group, cls in _ATTENTION_OPTION_GROUPS.items()
    for item in fields(cls)
    if item.name not in _FLAT_ATTENTION_FIELDS
}


def build_attention_config(
    config: TransformerConfig, *, cross: bool
) -> AttentionConfig:
    options: dict[str, dict[str, Any]] = {
        group: {} for group in _ATTENTION_OPTION_GROUPS
    }
    for name, value in config.attention_options.items():
        options[ATTENTION_OPTIONS[name]][name] = value
    # Attention-matching compaction works on full K/V, not an MLA latent.
    if options["cache"].get("attention_matching"):
        options["cache"].setdefault("use_mla", False)
    return AttentionConfig(
        shape=AttentionShapeConfig(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            cross_attention=cross,
        ),
        cache=AttentionCacheConfig(
            use_paged_cache=config.kv_cache in {"auto", "paged"},
            **options["cache"],
        ),
        position=AttentionPositionConfig(
            encoding=config.position,
            rope_base=config.rope_base,
            rope_scaling_type=config.rope_scaling,
            rope_scaling_factor=config.rope_scaling_factor,
            rope_original_context_length=config.rope_original_context_length,
            xpos_scale_base=config.xpos_scale_base,
        ),
        variant=AttentionVariantConfig(
            name=config.attention,
            backend=config.attention_kernel,
            frequency_modes=config.frequency_modes,
            use_swiglu=config.swiglu,
            **options["variant"],
        ),
        features=AttentionFeatureConfig(**options["features"]),
    )
