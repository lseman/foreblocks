"""Compatibility rules for transformer blocks, mixers and execution modes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .attention_config import ATTENTION_OPTIONS
from .blocks import Block, DecoderBlock

if TYPE_CHECKING:
    from .config import Role, TransformerConfig


def validate_blocks(config: TransformerConfig, blocks: tuple[Block, ...]) -> None:
    if not blocks or any(not isinstance(b, Block) for b in blocks):
        raise ValueError("blocks must be a nonempty sequence of Block descriptions")
    if config.share_layers or config.attention_pattern != "uniform":
        raise ValueError("blocks defines independent layers and their attention order")
    if config.mixer_options:
        raise ValueError("explicit blocks own their mixer_options")
    if config.variate_attention or config.moe_latent:
        raise ValueError("explicit blocks require token attention and full-width FFNs")
    if any(b.residual != blocks[0].residual for b in blocks):
        raise ValueError("all blocks must use the same residual stream layout")
    for block in blocks:
        options = block.layer_options()
        heads = options.get("n_heads", config.n_heads)
        eps = options.get("norm_eps", config.norm_eps)
        unknown = options.get("attention_options", {}).keys() - ATTENTION_OPTIONS.keys()
        if unknown:
            raise ValueError("unknown attention_options: " + ", ".join(sorted(unknown)))
        if heads <= 0 or config.d_model % heads or eps <= 0:
            raise ValueError(
                "each block requires heads dividing d_model and a positive norm epsilon"
            )


def _validate_mixers(config: TransformerConfig) -> None:
    from .sequence_mixers import SEQUENCE_MIXERS, validate_sequence_mixer_options

    if config.blocks is None:
        mixers = [(config.attention, config.mixer_options, config.n_heads)]
    else:
        mixers = []
        for block in config.blocks:
            options = block.layer_options()
            mixers.append(
                (
                    block.attention_name,
                    options.get("mixer_options", {}),
                    options.get("n_heads", config.n_heads),
                )
            )

    has_sequence_mixer = False
    for name, options, heads in mixers:
        _check_attention_name(name)
        if name in SEQUENCE_MIXERS:
            has_sequence_mixer = True
            validate_sequence_mixer_options(name, options, heads)
        elif options:
            raise ValueError("mixer_options require a registered sequence mixer")
    if has_sequence_mixer:
        if config.variate_attention:
            raise ValueError("sequence mixers do not support variate_attention")
        if config.share_layers and config.attention_pattern != "uniform":
            raise ValueError(
                "sequence mixers require uniform attention or independent layers"
            )
        if config.residual == "mod":
            raise ValueError("sequence mixers do not support MoD token routing")


def validate_components(config: TransformerConfig) -> None:
    """Check interactions between independently configured stack features."""
    _validate_mixers(config)
    _check_moe_options(config.moe_options)
    if config.gradient_checkpointing and config.residual in {"mhc", "attention"}:
        raise ValueError(
            f"gradient_checkpointing is incompatible with residual={config.residual!r}"
        )
    if config.variate_attention:
        conflicts = [
            name
            for name, conflict in {
                "patching='channel'": config.patching == "channel",
                f"residual={config.residual!r}": config.residual != "standard",
                "moe_experts": config.moe_experts > 0,
                f"attention_pattern={config.attention_pattern!r}": (
                    config.share_layers and config.attention_pattern != "uniform"
                ),
            }.items()
            if conflict
        ]
        if conflicts:
            raise ValueError(
                "variate_attention is incompatible with " + ", ".join(conflicts)
            )
    if config.contiguous_decoding:
        if not config.variate_attention or config.patching != "shared":
            raise ValueError(
                "contiguous_decoding requires variate_attention=True and "
                "patching='shared'"
            )
        if config.patch_stride != config.patch_len:
            raise ValueError("contiguous_decoding requires patch_stride == patch_len")


def validate_role(config: TransformerConfig, role: Role) -> None:
    if config.blocks is not None and any(
        isinstance(block, DecoderBlock) != (role == "decoder")
        for block in config.blocks
    ):
        raise ValueError(f"{role} stack requires {role.title()}Block descriptions")
    if role == "decoder":
        from .sequence_mixers import SEQUENCE_MIXERS

        if any(
            config.layer_attention(i) in SEQUENCE_MIXERS
            for i in range(config.num_layers)
        ):
            raise ValueError(
                "sequence mixers are encoder-only; decoder state is not supported"
            )
        if config.variate_attention:
            raise ValueError("variate_attention is only supported by the encoder")
        if config.residual == "mhc" and config.kv_cache in {"static", "paged"}:
            raise ValueError(
                "residual='mhc' does not support static or paged KV caches"
            )


def _check_attention_name(name: str) -> None:
    # Imported lazily: the backend registries pull in the attention modules.
    from foreblocks.nn.attention.variants.registry import ATTENTION_VARIANTS
    from foreblocks.nn.transformer.attention_backends import LAYER_ATTENTION_BACKENDS

    from .sequence_mixers import SEQUENCE_MIXERS

    attention_names = set(LAYER_ATTENTION_BACKENDS) | set(ATTENTION_VARIANTS.names())
    if name in attention_names and name in SEQUENCE_MIXERS:
        raise ValueError(f"sequence mixer {name!r} conflicts with an attention backend")
    known = attention_names | set(SEQUENCE_MIXERS)
    if name not in known:
        raise ValueError(
            f"unknown attention {name!r}; expected one of: {', '.join(sorted(known))}"
        )


# FeedForwardBlock arguments owned by flat fields, or live objects.
_MOE_RESERVED = {
    "self",
    "d_model",
    "dim_ff",
    "dropout",
    "use_swiglu",
    "activation",
    "use_moe",
    "num_experts",
    "top_k",
    "moe_use_latent",
    "moe_latent_dim",
    "moe_latent_d_ff",
    "moe_logger",
    "step_getter",
}


def _check_moe_options(options: Mapping[str, Any]) -> None:
    if not options:
        return
    import inspect

    from foreblocks.nn.moe.feedforward import FeedForwardBlock

    known = set(inspect.signature(FeedForwardBlock.__init__).parameters) - _MOE_RESERVED
    unknown = sorted(set(options) - known)
    if unknown:
        raise ValueError("unknown moe_options: " + ", ".join(unknown))
