"""Encoder-only sequence mixer adapters for attention/SSM hybrid stacks.

Factories return a module taking [B, T, D] and returning the mixed tensor
(or a tuple whose first element is that tensor). The surrounding transformer
layer owns the residual, normalization, dropout and feed-forward sublayers.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

from torch import nn

from ..component_registry import BLOCK_COMPONENTS
from .adapter import SequenceMixerAdapter
from .builtins import BUILTIN_MIXERS

if TYPE_CHECKING:
    from ..config import TransformerConfig


SequenceMixerFactory = Callable[..., nn.Module]
SEQUENCE_MIXERS: dict[str, SequenceMixerFactory] = {}


def register_sequence_mixer(name: str, factory: SequenceMixerFactory) -> None:
    """Register an encoder mixer. Factory signature: (config, **mixer_options)."""
    if not name.isidentifier() or name in SEQUENCE_MIXERS:
        raise ValueError(f"Invalid or duplicate sequence mixer name: {name!r}")
    if not callable(factory):
        raise TypeError("sequence mixer factory must be callable")
    SEQUENCE_MIXERS[name] = factory


for _name, _builtin in BUILTIN_MIXERS.items():
    register_sequence_mixer(_name, _builtin.factory)


def validate_sequence_mixer_options(name: str, options: dict, heads: int) -> None:
    kwargs = dict(options)
    if not isinstance(kwargs.pop("bidirectional", True), bool):
        raise ValueError("mixer_options['bidirectional'] must be boolean")
    try:
        inspect.signature(SEQUENCE_MIXERS[name]).bind(None, **kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid mixer_options for {name}: {exc}") from exc
    builtin = BUILTIN_MIXERS.get(name)
    if builtin is not None:
        BLOCK_COMPONENTS.options("mixer", builtin.spec(heads=heads, **options))


def build_sequence_mixer(name: str, config: TransformerConfig) -> SequenceMixerAdapter:
    validate_sequence_mixer_options(name, dict(config.mixer_options), config.n_heads)
    options = dict(config.mixer_options)
    bidirectional = options.pop("bidirectional", True)
    mixer = SEQUENCE_MIXERS[name](config, **options)
    if not isinstance(mixer, nn.Module):
        raise TypeError("sequence mixer factory must return an nn.Module")
    adapter = SequenceMixerAdapter(mixer, bidirectional=bidirectional)
    if name in BUILTIN_MIXERS:
        adapter._batch_directions = BUILTIN_MIXERS[name].batch_directions
    return adapter


__all__ = ["SEQUENCE_MIXERS", "SequenceMixerAdapter", "register_sequence_mixer"]
