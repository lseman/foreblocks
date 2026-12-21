"""Registry of serializable block descriptions, independent of PyTorch.

A component translates its own settings into the existing layer configuration.
Runtime construction stays in the respective mixer, FFN, norm and residual
builders. Register custom dataclasses before loading configurations using them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any

_FIELDS = {
    "mixer": {
        "attention", "n_heads", "n_kv_heads", "position", "rope_base",
        "attention_options", "mixer_options",
    },
    "ffn": {"ff_dim", "swiglu", "activation", "moe_experts", "moe_top_k", "moe_options"},
    "norm": {"norm", "norm_eps", "norm_placement"},
    "residual": {
        "residual", "mhc_streams", "mhc_sinkhorn_iters", "gate_budget",
        "gate_aux_weight", "attention_residual_mode", "attention_residual_block_size",
    },
}


@dataclass(frozen=True)
class _Registration:
    kind: str
    spec_type: type
    options: Callable[[Any], Mapping[str, Any]]
    decode: Callable[[dict[str, Any]], Any]


class BlockComponentRegistry:
    """Names are scoped by component category; registrations never overwrite."""

    def __init__(self) -> None:
        self._by_name: dict[tuple[str, str], _Registration] = {}
        self._by_type: dict[tuple[str, type], _Registration] = {}

    def register(
        self,
        category: str,
        spec_type: type,
        layer_options: Callable[[Any], Mapping[str, Any]],
        *,
        kind: str | None = None,
        decode: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        if category not in _FIELDS:
            raise ValueError(f"Unknown block component category: {category}")
        if not isinstance(spec_type, type) or not is_dataclass(spec_type):
            raise TypeError("block components must be dataclass types")
        if not spec_type.__dataclass_params__.frozen:
            raise TypeError("block component dataclasses must be frozen")
        if any(item.name == "kind" for item in fields(spec_type)):
            raise ValueError("kind is reserved for the serialized component name")
        kind = spec_type.__name__ if kind is None else kind
        if not isinstance(kind, str) or not kind:
            raise ValueError("component kind must be a nonempty string")
        if (category, kind) in self._by_name or (category, spec_type) in self._by_type:
            raise ValueError(f"Duplicate {category} component: {kind}")
        registration = _Registration(
            kind, spec_type, layer_options,
            decode if decode is not None else lambda values: spec_type(**values),
        )
        self._by_name[category, kind] = registration
        self._by_type[category, spec_type] = registration

    def names(self, category: str) -> tuple[str, ...]:
        if category not in _FIELDS:
            raise ValueError(f"Unknown block component category: {category}")
        return tuple(sorted(kind for cat, kind in self._by_name if cat == category))

    def _registration(self, category: str, component: object) -> _Registration:
        try:
            return self._by_type[category, type(component)]
        except KeyError:
            raise ValueError(
                f"Unknown {category} block component: {type(component).__name__}"
            ) from None

    def options(self, category: str, component: object) -> dict[str, Any]:
        options = dict(self._registration(category, component).options(component))
        unknown = options.keys() - _FIELDS[category]
        if unknown:
            raise ValueError(f"Invalid {category} layer options: {sorted(unknown)}")
        if category == "mixer" and not {"attention", "n_heads"} <= options.keys():
            raise ValueError("mixer components must provide attention and n_heads")
        return options

    def encode(self, category: str, component: object) -> dict[str, Any]:
        registration = self._registration(category, component)
        return {**asdict(component), "kind": registration.kind}

    def decode(self, category: str, data: Mapping[str, Any]) -> Any:
        values = dict(data)
        kind = values.pop("kind", None)
        registration = self._by_name.get((category, kind))
        if registration is None:
            raise ValueError(f"Unknown {category} block component: {kind}")
        component = registration.decode(values)
        if type(component) is not registration.spec_type:
            raise TypeError(f"decoder returned an invalid {category} component: {kind}")
        self.options(category, component)
        return component


BLOCK_COMPONENTS = BlockComponentRegistry()
register_block_component = BLOCK_COMPONENTS.register

__all__ = ["BLOCK_COMPONENTS", "BlockComponentRegistry", "register_block_component"]
