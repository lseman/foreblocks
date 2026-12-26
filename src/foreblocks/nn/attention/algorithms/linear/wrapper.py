"""foreblocks.nn.attention.algorithms.linear.wrapper.

Modular linear attention with swappable backends.

Dispatches to the registered linear-attention implementations based on a string key, all implementing the same
drop-in forward API. Use when you need to switch backends without changing
model code.

Core API:
- ModernLinearAttention: backend-dispatching wrapper with unified forward API

"""

from __future__ import annotations

from importlib import import_module
from typing import Literal

import torch
import torch.nn as nn

from foreblocks.nn.attention._linear_backends import LINEAR_ALIASES, linear_backend

# Optional overrides only. Defaults live in the concrete backend constructors.
_DELTA_OPTIONS = {"d_key", "d_val", "use_short_conv", "eps", "cross_attention"}
_OPTIONS = {
    "rda": {"num_features"},
    "gla": {
        "gate_logit_normalizer",
        "gate_low_rank_dim",
        "clamp_min",
        "use_output_gate",
    },
    "deltanet": {"conv_size"},
    "gated_delta": _DELTA_OPTIONS
    | {"beta_max", "use_mamba_gate", "attention_type", "freq_modes"},
    "pgdn": _DELTA_OPTIONS | {"squash_x", "squash_eps", "log_atk_scale_init", "use_triton"},
    "gdn2": _DELTA_OPTIONS | {"allow_neg_eigval", "attention_type", "freq_modes"},
    "kimi": {
        "shortconv_mode",
        "safe_updates",
        "alpha_min",
        "use_triton",
        "cross_attention",
        "d_key",
        "d_val",
        "expand_v",
    },
}


def _backend_options(
    name: str, state: str, mode: str, chunk_size: int, options: dict
) -> dict:
    """Translate wrapper conventions while preserving explicit backend overrides."""
    if mode not in {"chunk", "recurrent"}:
        raise ValueError("mode must be chunk or recurrent")
    backend = LINEAR_ALIASES.get(name, name)
    kwargs = {key: value for key, value in options.items() if key in _OPTIONS[backend]}
    if options.get("position_config") is not None:
        kwargs["position_config"] = options["position_config"]
    if backend == "rda":
        kwargs.update(
            feature_map=state, chunk_size=chunk_size if mode == "chunk" else 1
        )
    elif backend in {"gla", "deltanet"}:
        kwargs.update(mode=mode, chunk_size=chunk_size)
    else:
        kwargs["chunk_size"] = chunk_size if mode == "chunk" else 0
        kwargs["conv_kernel"] = options.get("conv_kernel", options.get("conv_size", 4))
        if backend == "gated_delta" and state.lower() in {
            "mamba",
            "mamba2",
            "legacy",
            "sigmoid",
        }:
            kwargs.setdefault("use_mamba_gate", state.lower() in {"mamba", "mamba2"})
        if backend == "kimi" and "use_short_conv" in options:
            kwargs.setdefault(
                "shortconv_mode", "depthwise" if options["use_short_conv"] else "off"
            )
    return kwargs


class ModernLinearAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        backend: Literal[
            "pgdn",
            "rda",
            "gla",
            "deltanet",
            "gated_delta",
            "gated_deltanet",
            "gated_deltanet2",
            "gdn2",
            "kimi",
        ] = "rda",
        state: str = "elu",
        mode: Literal["chunk", "recurrent"] = "chunk",
        chunk_size: int = 64,
        pos_encoding_type: str = "sinusoidal",
        **backend_kwargs,
    ):
        super().__init__()
        self.backend_name = backend
        self.d_model = d_model
        self.n_heads = n_heads
        self.mode = mode
        spec = linear_backend(backend)
        options = _backend_options(backend, state, mode, chunk_size, backend_kwargs)
        position = options.get("position_config")
        self.pos_encoding_type = (
            position.encoding if position is not None else pos_encoding_type
        )
        module_name, class_name = spec.path.rsplit(".", 1)
        backend_class = getattr(import_module(module_name), class_name)
        self.impl = backend_class(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            pos_encoding_type=self.pos_encoding_type,
            **options,
        )

    @property
    def state_key(self) -> str:
        return linear_backend(self.backend_name).state_keys[0]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        layer_state: dict | None = None,
    ) -> tuple[torch.Tensor, None, dict | None]:
        output, weights, next_state = self.impl(
            query, key, value, attn_mask, key_padding_mask, is_causal, layer_state
        )

        # Some implementations update the supplied state in place.
        return output, weights, layer_state if next_state is None else next_state

    def reset_state(self, layer_state: dict) -> None:
        for key in linear_backend(self.backend_name).state_keys:
            layer_state.pop(key, None)
