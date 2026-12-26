"""Immutable descriptions of mixer, feed-forward, norm and residual components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class RoPE:
    base: float = 10000.0


@dataclass(frozen=True)
class GQA:
    heads: int
    kv_heads: int
    position: RoPE = RoPE()
    qk_norm: bool = False

    def __post_init__(self):
        if self.heads < 1 or self.kv_heads < 1 or self.heads % self.kv_heads:
            raise ValueError("kv_heads must be positive and divide heads")
        if not isinstance(self.position, RoPE) or self.position.base <= 0:
            raise ValueError("GQA requires RoPE with a positive base")


@dataclass(frozen=True)
class AttentionMixer:
    """Declarative access to any registered attention variant or backend."""

    backend: str
    heads: int
    kv_heads: int | None = None
    position: RoPE | None = RoPE()
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Like TransformerConfig's option mappings, take an independent copy.
        object.__setattr__(self, "options", dict(self.options))
        if not self.backend:
            raise ValueError("attention backend must be nonempty")
        if self.kv_heads is not None and (
            self.kv_heads < 1 or self.heads % self.kv_heads
        ):
            raise ValueError("kv_heads must be positive and divide heads")


@dataclass(frozen=True)
class GatedDeltaNet:
    heads: int


@dataclass(frozen=True)
class GatedDeltaNet2:
    heads: int
    position: RoPE | None = None


@dataclass(frozen=True)
class Mamba2:
    """Foreblocks Mamba-2 sequence mixer (encoder only)."""

    heads: int = 4
    expand: int = 2
    d_state: int = 128
    d_conv: int = 4
    groups: int = 1
    chunk_size: int = 256
    bidirectional: bool = True
    use_triton_ssd: bool = True


@dataclass(frozen=True)
class Mamba3:
    """Foreblocks Mamba-3 sequence mixer (encoder only)."""

    heads: int = 4
    expand: int = 2
    d_state: int = 16
    groups: int = 1
    chunk_size: int = 256
    rope_fraction: float = 0.5
    bidirectional: bool = True
    use_triton_ssd: bool = True


@dataclass(frozen=True)
class Raven:
    """Foreblocks Raven sparse slot mixer (encoder only, optional FLA backend)."""

    heads: int = 4
    slots: int = 64
    top_k: int = 16
    decay_type: Literal["Mamba2", "GLA"] = "Mamba2"
    bidirectional: bool = True


@dataclass(frozen=True)
class SwiGLU:
    hidden_dim: int


@dataclass(frozen=True)
class DenseFFN:
    """Non-gated dense feed-forward with an independently chosen activation."""

    hidden_dim: int
    activation: str = "gelu"


@dataclass(frozen=True)
class MoE:
    expert: SwiGLU
    num_experts: int
    top_k: int = 2


@dataclass(frozen=True)
class RMSNorm:
    eps: float = 1e-5


@dataclass(frozen=True)
class LayerNorm:
    eps: float = 1e-5


@dataclass(frozen=True)
class Residual:
    """Add each sublayer's output to its input."""


@dataclass(frozen=True)
class MHC:
    """Carry parallel residual streams across the stack."""

    streams: int = 4


@dataclass(frozen=True)
class AttnRes:
    """Accumulate attention-weighted residuals across layers."""
