"""Immutable architecture descriptions. Each occurrence builds a separate layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..component_registry import BLOCK_COMPONENTS, register_block_component
from .options import register_builtin_components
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

register_builtin_components()

_CATEGORIES = ("mixer", "ffn", "norm", "residual")


@dataclass(frozen=True)
class EncoderBlock:
    """One layer composed of four registered, frozen dataclass descriptions."""

    mixer: object
    ffn: object
    norm: object = RMSNorm()
    residual: object = Residual()

    def __post_init__(self):
        self.layer_options()

    @property
    def attention_name(self) -> str:
        return BLOCK_COMPONENTS.options("mixer", self.mixer)["attention"]

    def layer_options(self) -> dict[str, Any]:
        options = {}
        for category in _CATEGORIES:
            options.update(BLOCK_COMPONENTS.options(category, getattr(self, category)))
        return options

    def to_dict(self):
        data = {
            key: BLOCK_COMPONENTS.encode(key, getattr(self, key)) for key in _CATEGORIES
        }
        if isinstance(self, DecoderBlock):
            data["cross_attention"] = (
                BLOCK_COMPONENTS.encode("mixer", self.cross_attention)
                if isinstance(self.cross_attention, GQA)
                else self.cross_attention
            )
        return data

    @classmethod
    def from_dict(cls, data):
        cross = {}
        block_type = DecoderBlock if "cross_attention" in data else EncoderBlock
        if block_type is DecoderBlock:
            value = data["cross_attention"]
            cross["cross_attention"] = (
                BLOCK_COMPONENTS.decode("mixer", value)
                if isinstance(value, dict)
                else value
            )
        return block_type(
            *(BLOCK_COMPONENTS.decode(key, data[key]) for key in _CATEGORIES),
            **cross,
        )


@dataclass(frozen=True)
class DecoderBlock(EncoderBlock):
    """Causal target mixer followed by cross-attention over encoder memory."""

    cross_attention: GQA | Literal["gated_delta", "gdn2"] = field(kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.cross_attention, GQA) and self.cross_attention not in (
            "gated_delta",
            "gdn2",
        ):
            raise TypeError("cross_attention must be GQA, gated_delta, or gdn2")


# Compatibility with the original encoder-only spelling and pickles.
Block = EncoderBlock

__all__ = [
    "RoPE",
    "GQA",
    "AttentionMixer",
    "GatedDeltaNet",
    "GatedDeltaNet2",
    "Mamba2",
    "Mamba3",
    "Raven",
    "SwiGLU",
    "DenseFFN",
    "MoE",
    "RMSNorm",
    "LayerNorm",
    "Residual",
    "MHC",
    "AttnRes",
    "Block",
    "EncoderBlock",
    "DecoderBlock",
    "BLOCK_COMPONENTS",
    "register_block_component",
]
