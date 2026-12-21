"""Immutable architecture descriptions. Each occurrence builds a separate layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .component_registry import BLOCK_COMPONENTS, register_block_component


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


def _attention_options(spec, name: str) -> dict[str, Any]:
    if spec.heads < 1:
        raise ValueError("mixer must specify a positive head count")
    rope = getattr(spec, "position", None)
    if rope is not None and (not isinstance(rope, RoPE) or rope.base <= 0):
        raise ValueError("position must be RoPE with a positive base")
    return dict(
        attention=name, n_heads=spec.heads, n_kv_heads=None,
        position="rope" if rope is not None else "none",
        rope_base=rope.base if rope is not None else 10000.0,
        attention_options={}, mixer_options={},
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
        not 0 < spec.rope_fraction <= 1
        or int(spec.d_state * spec.rope_fraction) < 2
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
        moe_options={"swiglu_hidden_dim": expert.hidden_dim} if gated and not moe else {},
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


register_block_component(
    "mixer", GQA, _gqa_options, decode=lambda v: _decode_rope(GQA, v)
)
register_block_component(
    "mixer", AttentionMixer, _generic_attention_options,
    decode=lambda v: _decode_rope(AttentionMixer, v),
)
register_block_component(
    "mixer", GatedDeltaNet, lambda s: _attention_options(s, "gated_deltanet")
)
register_block_component(
    "mixer", GatedDeltaNet2, lambda s: _attention_options(s, "gdn2"),
    decode=lambda v: _decode_rope(GatedDeltaNet2, v),
)
register_block_component("mixer", Mamba2, lambda s: _mamba_options(s, "mamba2"))
register_block_component("mixer", Mamba3, lambda s: _mamba_options(s, "mamba3"))
register_block_component("mixer", Raven, _raven_options)
register_block_component("ffn", SwiGLU, _ffn_options)
register_block_component("ffn", DenseFFN, _ffn_options)
register_block_component(
    "ffn", MoE, _ffn_options,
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
            key: BLOCK_COMPONENTS.encode(key, getattr(self, key))
            for key in _CATEGORIES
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
                if isinstance(value, dict) else value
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
            "gated_delta", "gdn2",
        ):
            raise TypeError("cross_attention must be GQA, gated_delta, or gdn2")


# Compatibility with the original encoder-only spelling and pickles.
Block = EncoderBlock
