"""Translate built-in component descriptions into validated layer settings."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..component_registry import register_block_component
from .specs import (
    GQA,
    MHC,
    AttentionMixer,
    AttnRes,
    DenseFFN,
    GatedDeltaNet,
    GatedDeltaNet2,
    LayerNorm,
    Mamba2,
    Mamba3,
    MoE,
    Raven,
    Residual,
    RMSNorm,
    RoPE,
    SwiGLU,
)


def _attention_options(spec, name: str) -> dict[str, Any]:
    if spec.heads < 1:
        raise ValueError("mixer must specify a positive head count")
    rope = getattr(spec, "position", None)
    if rope is not None and (not isinstance(rope, RoPE) or rope.base <= 0):
        raise ValueError("position must be RoPE with a positive base")
    return dict(
        attention=name,
        n_heads=spec.heads,
        n_kv_heads=None,
        position="rope" if rope is not None else "none",
        rope_base=rope.base if rope is not None else 10000.0,
        attention_options={},
        mixer_options={},
    )


def _gqa_options(spec: GQA) -> dict[str, Any]:
    return dict(
        _attention_options(spec, "standard"),
        n_kv_heads=spec.kv_heads,
        attention_options={"use_mla": False, "qk_norm": spec.qk_norm},
    )


def _generic_attention_options(spec: AttentionMixer) -> dict[str, Any]:
    return dict(
        _attention_options(spec, spec.backend),
        n_kv_heads=spec.kv_heads,
        attention_options=dict(spec.options),
    )


def _decode_rope(cls, values):
    if values.get("position") is not None:
        values["position"] = RoPE(**values["position"])
    return cls(**values)


def _sequence_options(spec, name: str) -> dict[str, Any]:
    options = _attention_options(spec, name)
    mixer_options = asdict(spec)
    mixer_options.pop("heads")
    return dict(options, mixer_options=mixer_options)


def _mamba_options(spec, name: str) -> dict[str, Any]:
    if min(spec.expand, spec.d_state, spec.groups, spec.chunk_size) < 1:
        raise ValueError("Mamba dimensions, groups and chunk_size must be positive")
    if spec.heads % spec.groups:
        raise ValueError("Mamba groups must divide heads")
    if name == "mamba2" and spec.d_conv < 1:
        raise ValueError("Mamba d_conv must be positive")
    if name == "mamba3" and (
        not 0 < spec.rope_fraction <= 1 or int(spec.d_state * spec.rope_fraction) < 2
    ):
        raise ValueError("Mamba3 requires at least two rotary state dimensions")
    return _sequence_options(spec, name)


def _raven_options(spec: Raven) -> dict[str, Any]:
    if not 1 <= spec.top_k <= spec.slots:
        raise ValueError("Raven top_k must be between 1 and slots")
    if spec.decay_type not in ("Mamba2", "GLA"):
        raise ValueError("Raven decay_type must be Mamba2 or GLA")
    return _sequence_options(spec, "raven")


def _ffn_options(spec: SwiGLU | DenseFFN | MoE) -> dict[str, Any]:
    moe = isinstance(spec, MoE)
    expert = spec.expert if moe else spec
    if moe and (
        not isinstance(expert, SwiGLU) or not 1 <= spec.top_k <= spec.num_experts
    ):
        raise ValueError("MoE requires SwiGLU and top_k between 1 and num_experts")
    if expert.hidden_dim < 1:
        raise ValueError("FFN requires a positive hidden_dim")
    gated = isinstance(expert, SwiGLU)
    options = dict(
        ff_dim=expert.hidden_dim,
        swiglu=gated,
        moe_experts=spec.num_experts if moe else 0,
        moe_top_k=spec.top_k if moe else 1,
        moe_options={"swiglu_hidden_dim": expert.hidden_dim}
        if gated and not moe
        else {},
    )
    if not gated:
        if expert.activation not in {"gelu", "relu", "silu", "mish"}:
            raise ValueError("DenseFFN activation must be gelu, relu, silu, or mish")
        options["activation"] = expert.activation
    return options


def _norm_options(spec, name: str) -> dict[str, Any]:
    if spec.eps <= 0:
        raise ValueError("normalization requires a positive norm epsilon")
    return dict(norm=name, norm_eps=spec.eps)


def _mhc_options(spec: MHC) -> dict[str, Any]:
    if spec.streams < 1:
        raise ValueError("MHC requires positive streams")
    return dict(residual="mhc", mhc_streams=spec.streams)


def register_builtin_components() -> None:
    """Install the built-in codecs once when the blocks package loads."""
    register_block_component(
        "mixer", GQA, _gqa_options, decode=lambda v: _decode_rope(GQA, v)
    )
    register_block_component(
        "mixer",
        AttentionMixer,
        _generic_attention_options,
        decode=lambda v: _decode_rope(AttentionMixer, v),
    )
    register_block_component(
        "mixer", GatedDeltaNet, lambda s: _attention_options(s, "gated_deltanet")
    )
    register_block_component(
        "mixer",
        GatedDeltaNet2,
        lambda s: _attention_options(s, "gdn2"),
        decode=lambda v: _decode_rope(GatedDeltaNet2, v),
    )
    register_block_component("mixer", Mamba2, lambda s: _mamba_options(s, "mamba2"))
    register_block_component("mixer", Mamba3, lambda s: _mamba_options(s, "mamba3"))
    register_block_component("mixer", Raven, _raven_options)
    register_block_component("ffn", SwiGLU, _ffn_options)
    register_block_component("ffn", DenseFFN, _ffn_options)
    register_block_component(
        "ffn",
        MoE,
        _ffn_options,
        decode=lambda v: MoE(**{**v, "expert": SwiGLU(**v["expert"])}),
    )
    register_block_component("norm", RMSNorm, lambda s: _norm_options(s, "rms"))
    register_block_component("norm", LayerNorm, lambda s: _norm_options(s, "layer"))
    register_block_component(
        "residual", Residual, lambda s: dict(residual="standard", mhc_streams=4)
    )
    register_block_component("residual", MHC, _mhc_options)
    register_block_component(
        "residual", AttnRes, lambda s: dict(residual="attention", mhc_streams=4)
    )
