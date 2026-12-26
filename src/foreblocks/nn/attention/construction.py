"""Register attention components on their owner, preserving checkpoint names."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from foreblocks.nn.attention.config import AttentionConfig, AttentionPositionConfig
from foreblocks.nn.attention.preparation.position import build_rotary_embedding
from foreblocks.nn.embeddings.symplectic import AdaptiveWarp, SyPERotator

if TYPE_CHECKING:
    from foreblocks.nn.attention.multihead import MultiAttention


PROJECTED_VARIANTS = {
    "standard",
    "sype",
    "prob_sparse",
    "softpick",
    "sliding_window",
    "dilated_sliding_window",
    "dilated_window",
    "nsa",
    "moba",
}


def initialize_modules(module: MultiAttention, config: AttentionConfig) -> None:
    """Keep initialization order stable for seeded models and saved weights."""
    variant = config.variant
    module.pos_encoding_type = str(config.position.encoding)
    if variant.name in PROJECTED_VARIANTS:
        _init_projections(module, variant.use_swiglu)
        _init_positions(module, config.position)
        module.nsa_gate_proj = (
            nn.Linear(module.head_dim, 3, bias=True) if variant.name == "nsa" else None
        )
        return

    module.use_rotary = module.use_sype = module.use_alibi = False
    module.rotary_emb = module.sype_warp = module.sype_rotator = None
    module.alibi_bias = module.nsa_gate_proj = None
    module.kv_down_proj = module.k_up_proj = module.v_up_proj = None
    _init_spectral(module, variant.name, variant.frequency_modes)


def _init_projections(module: MultiAttention, use_swiglu: bool) -> None:
    # QKV projections
    module.q_proj = nn.Linear(module.d_model, module.d_model, bias=False)
    module.k_proj = nn.Linear(module.d_model, module.kv_dim, bias=False)
    module.v_proj = nn.Linear(module.d_model, module.kv_dim, bias=False)

    # Output projection (optionally a SWiGLU MLP)
    if use_swiglu:
        module.out_proj = nn.Sequential(
            nn.Linear(module.d_model, module.d_model * 4, bias=False),
            nn.SiLU(),
            nn.Linear(module.d_model * 4, module.d_model, bias=False),
        )
    else:
        module.out_proj = nn.Linear(module.d_model, module.d_model)

    module.dropout = nn.Dropout(module.dropout_p)

    if module.use_mla:
        module.kv_down_proj = nn.Linear(
            module.d_model, module.kv_latent_dim, bias=False
        )
        module.k_up_proj = nn.Linear(module.kv_latent_dim, module.kv_dim, bias=False)
        module.v_up_proj = nn.Linear(module.kv_latent_dim, module.kv_dim, bias=False)
        module.k_proj = None
        module.v_proj = None
    else:
        module.kv_down_proj = None
        module.k_up_proj = None
        module.v_up_proj = None


def _init_positions(module: MultiAttention, position: AttentionPositionConfig) -> None:
    # RoPE (self-attention only)
    rotary_dim = module.head_dim - module.head_dim % 2
    module.use_rotary = (
        position.encoding == "rope" and not module.cross_attention and rotary_dim > 0
    )
    module.rotary_emb = (
        build_rotary_embedding(rotary_dim, position) if module.use_rotary else None
    )

    # ALiBi (self-attention only; not applicable to cross-attention)
    module.use_alibi = (position.encoding == "alibi") and not module.cross_attention
    if module.use_alibi:
        from foreblocks.nn.embeddings.alibi_bias import ALiBiPositionalBias

        module.alibi_bias = ALiBiPositionalBias(num_heads=module.n_heads)
    else:
        module.alibi_bias = None

    # SyPE (self-attention only)
    module.use_sype = (module.attention_type == "sype") and (not module.cross_attention)
    if module.use_sype:
        module.sype_warp = AdaptiveWarp(module.d_model)
        module.sype_rotator = SyPERotator(module.head_dim)
    else:
        module.sype_warp = None
        module.sype_rotator = None


def _init_spectral(
    module: MultiAttention, attention_type: str, freq_modes: int
) -> None:
    if attention_type == "frequency":
        from foreblocks.nn.attention.algorithms.spectral.frequency import (
            FrequencyAttention,
        )

        module.freq_attention = FrequencyAttention(
            module.d_model, module.n_heads, module.dropout_p, modes=freq_modes
        )
    elif attention_type == "dwt":
        from foreblocks.nn.attention.algorithms.spectral.wavelet import (
            DWTAttention,
        )

        module.dwt_attention = DWTAttention(
            module.d_model, module.n_heads, module.dropout_p, modes=freq_modes
        )
    elif attention_type == "autocor":
        from foreblocks.nn.attention.algorithms.spectral.autocorrelation import (
            AutoCorrelation,
            AutoCorrelationLayer,
        )

        autocorr = AutoCorrelation(
            mask_flag=True,
            factor=1,
            attention_dropout=0.1,
            output_attention=False,
        )
        module.freq_attention = AutoCorrelationLayer(
            correlation=autocorr,
            d_model=module.d_model,
            n_heads=module.n_heads,
        )
