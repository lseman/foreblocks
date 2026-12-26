"""Registry of attention algorithm variants."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib import import_module
from typing import NamedTuple

from foreblocks.nn.attention.variants.base import AttentionImpl, AttentionOwner

VariantFactory = Callable[[AttentionOwner], AttentionImpl]


class AttentionVariantRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, VariantFactory] = {}

    def register(self, *names: str):
        def decorator(factory: VariantFactory) -> VariantFactory:
            for name in names:
                key = name.lower()
                if key in self._factories:
                    raise ValueError(f"attention variant {key!r} is already registered")
                self._factories[key] = factory
            return factory

        return decorator

    def create(self, name: str, context: AttentionOwner) -> AttentionImpl:
        try:
            factory = self._factories[name.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown attention type: {name}") from exc
        return factory(context)

    def names(self) -> tuple[str, ...]:
        return tuple(self._factories)


ATTENTION_VARIANTS = AttentionVariantRegistry()


def register_attention_variant(*names: str):
    """Register a custom attention variant factory under one or more names."""
    return ATTENTION_VARIANTS.register(*names)


def _build_builtin(
    module: str, class_name: str, context: AttentionOwner
) -> AttentionImpl:
    implementation = getattr(
        import_module(f"foreblocks.nn.attention.variants.{module}"), class_name
    )
    return implementation(context)


class _BuiltinVariant(NamedTuple):
    names: tuple[str, ...]
    module: str
    implementation: str
    projected: bool = True
    discover_backends: bool = True


# Descriptors contain import paths so configuration never loads implementations.
_BUILTINS = (
    _BuiltinVariant(("standard",), "standard", "StandardAttentionImpl"),
    _BuiltinVariant(
        ("sype",), "standard", "StandardAttentionImpl", discover_backends=False
    ),
    _BuiltinVariant(("prob_sparse",), "prob_sparse", "ProbSparseAttentionImpl"),
    _BuiltinVariant(("nsa",), "nsa", "NSAAttentionImpl"),
    _BuiltinVariant(("moba",), "moba", "MoBAAttentionImpl", discover_backends=False),
    _BuiltinVariant(
        ("sliding_window",), "sliding_window", "SlidingWindowAttentionImpl"
    ),
    _BuiltinVariant(
        ("dilated_sliding_window", "dilated_window"),
        "dilated_sliding_window",
        "DilatedSlidingWindowAttentionImpl",
    ),
    _BuiltinVariant(("softpick",), "softpick", "SoftpickAttentionImpl"),
    _BuiltinVariant(
        ("frequency", "dwt", "autocor"),
        "spectral",
        "SpectralAttentionImpl",
        projected=False,
        discover_backends=False,
    ),
)

PROJECTED_VARIANTS = frozenset(
    name for spec in _BUILTINS if spec.projected for name in spec.names
)
BACKEND_DISCOVERY_VARIANTS = frozenset(
    name for spec in _BUILTINS if spec.discover_backends for name in spec.names
)

for _spec in _BUILTINS:
    ATTENTION_VARIANTS.register(*_spec.names)(
        partial(_build_builtin, _spec.module, _spec.implementation)
    )

__all__ = [
    "ATTENTION_VARIANTS",
    "AttentionVariantRegistry",
    "VariantFactory",
    "register_attention_variant",
]
