"""Tensor and reporting views of the forecasting supernet's search choices."""

from typing import Any

import torch
import torch.nn.functional as F

from ..common.block_wrappers import _layer_component
from ..common.norms import NORM_NAMES


def _component_choices(component, role):
    """Read each first-layer choice once, retaining gradients for search."""
    stack = getattr(component, "transformer", None)
    if stack is None:
        stack = getattr(component, "rnn", None)
    layers = getattr(stack, "layers", None)
    if not layers:
        return
    for key, prefix in (("self_attn", "self"), ("cross_attn", "cross")):
        if prefix == "cross" and role == "encoder":
            continue
        block = _layer_component(layers[0], key)
        for suffix, attr, names in (
            (prefix + "_attention", "attn_alphas", "MODES"),
            (
                "attention_position"
                if prefix == "self"
                else "cross_attention_position",
                "position_alphas",
                "POSITION_MODES",
            ),
        ):
            logits = getattr(block, attr, None)
            if logits is not None:
                yield f"{role}_{suffix}", getattr(block, names, ()), logits.softmax(0)
    ffn = _layer_component(layers[0], "ffn")
    modes = getattr(ffn, "MODE_NAMES", ())
    logits = getattr(ffn, "ffn_alphas", None)
    mode = getattr(ffn, "ffn_mode", None)
    if logits is not None:
        probs = logits.softmax(0)
    elif isinstance(mode, str) and mode in modes:
        probs = next(ffn.parameters()).new_zeros(len(modes))
        probs[modes.index(mode)] = 1.0
    else:
        return
    yield f"{role}_ffn", modes, probs


def _component_alphas(component, role):
    return {key: probs for key, _, probs in _component_choices(component, role)}


def _component_weights(component, role):
    return {
        key: dict(zip(names, probs.tolist()))
        for key, names, probs in _component_choices(component, role)
        if names
    }


class SearchWeights:
    """Architecture inspection methods shared by the tensor and named views."""

    def get_all_alphas(self) -> dict[str, torch.Tensor]:
        """Extract all architecture parameters"""
        alphas = {}

        # Normalization alphas
        if hasattr(self, "norm_alpha"):
            alphas["norm"] = F.softmax(self.norm_alpha, dim=0)

        # Cell alphas
        for i, cell in enumerate(self.cells):
            if hasattr(cell, "edges"):
                for j, edge in enumerate(cell.edges):
                    if hasattr(edge, "get_alphas"):
                        alphas[f"cell_{i}_edge_{j}"] = edge.get_alphas()

        # Encoder/decoder transformer search alphas
        if self.forecast_encoder is not None:
            alphas["encoder"] = torch.tensor([1.0], device=self.norm_alpha.device)
            patch_alpha = getattr(
                getattr(self.forecast_encoder, "transformer", None),
                "patch_alpha_logits",
                None,
            )
            if patch_alpha is not None:
                alphas["encoder_tokenizer"] = F.softmax(patch_alpha, dim=0)
            alphas.update(_component_alphas(self.forecast_encoder, "encoder"))
        if self.forecast_decoder is not None:
            alphas["decoder"] = torch.tensor([1.0], device=self.norm_alpha.device)
            if hasattr(self.forecast_decoder, "decode_style_alphas"):
                alphas["decoder_style"] = F.softmax(
                    self.forecast_decoder.decode_style_alphas, dim=0
                )
            if hasattr(self, "decoder_query_alphas"):
                alphas["decoder_query_generator"] = F.softmax(
                    self.decoder_query_alphas, dim=0
                )
            alphas.update(_component_alphas(self.forecast_decoder, "decoder"))
            if hasattr(self.forecast_decoder, "memory_query_alphas"):
                alphas["decoder_memory_queries"] = F.softmax(
                    self.forecast_decoder.memory_query_alphas, dim=0
                )

        return alphas

    def derive_discrete_architecture(self, threshold: float = 0.3) -> dict[str, Any]:
        """Derive discrete architecture from continuous weights"""
        discrete_arch = {}
        weights = self.get_operation_weights()

        for component_name, component_weights in weights.items():
            if not component_weights:  # Skip empty weight dictionaries
                continue

            above_threshold = {
                op: w
                for op, w in component_weights.items()
                if float(w) >= float(threshold)
            }
            candidate_pool = above_threshold if above_threshold else component_weights
            max_op = max(candidate_pool, key=candidate_pool.get)
            max_weight = candidate_pool[max_op]

            if component_name.startswith("cell_"):
                parts = component_name.split("_")
                if len(parts) >= 2:
                    cell_name = f"cell_{parts[1]}"
                    if cell_name not in discrete_arch:
                        discrete_arch[cell_name] = {}
                    edge_name = "_".join(parts[2:]) if len(parts) > 2 else "edge"
                    discrete_arch[cell_name][edge_name] = {
                        "operation": max_op,
                        "weight": max_weight,
                        "passed_threshold": max_op in above_threshold,
                    }
            else:
                discrete_arch[component_name] = {
                    "type": max_op,
                    "weight": max_weight,
                    "passed_threshold": max_op in above_threshold,
                }

        return discrete_arch

    @torch.no_grad()
    def get_operation_weights(self) -> dict[str, dict[str, float]]:
        """Get normalized operation weights"""
        weights = {}

        # Normalization weights
        if hasattr(self, "norm_alpha"):
            norm_names = list(NORM_NAMES)
            soft_norm = F.softmax(self.norm_alpha, dim=0)
            weights["norm"] = {
                name: weight.item()
                for name, weight in zip(norm_names, soft_norm[: len(norm_names)])
            }

        # Cell weights
        for i, cell in enumerate(self.cells):
            if hasattr(cell, "edges"):
                for j, edge in enumerate(cell.edges):
                    if hasattr(edge, "get_alphas") and hasattr(edge, "available_ops"):
                        try:
                            alphas = edge.get_alphas()
                            if alphas.numel() > 0:
                                weights[f"cell_{i}_edge_{j}"] = dict(
                                    zip(edge.available_ops, alphas.tolist())
                                )
                        except Exception:
                            continue

        weights["encoder"] = (
            {"transformer": 1.0} if self.forecast_encoder is not None else {}
        )
        weights["decoder"] = (
            {"transformer": 1.0} if self.forecast_decoder is not None else {}
        )

        if self.forecast_encoder is not None:
            patch_alpha = getattr(
                getattr(self.forecast_encoder, "transformer", None),
                "patch_alpha_logits",
                None,
            )
            if patch_alpha is not None:
                soft_patch = F.softmax(patch_alpha, dim=0)
                weights["encoder_tokenizer"] = {
                    name: weight.item()
                    for name, weight in zip(
                        getattr(
                            getattr(self.forecast_encoder, "transformer", None),
                            "patch_mode_names",
                            ["direct", "patch_16"],
                        ),
                        soft_patch,
                    )
                }
            weights.update(_component_weights(self.forecast_encoder, "encoder"))
        if self.forecast_decoder is not None:
            decoder = self.forecast_decoder
            style_names = getattr(
                decoder,
                "decode_style_names",
                ("autoregressive", "informer", "autoformer"),
            )
            if hasattr(decoder, "decode_style_alphas"):
                probs = F.softmax(decoder.decode_style_alphas.detach(), dim=0)
                weights["decoder_style"] = dict(zip(style_names, probs.tolist()))
            elif getattr(decoder, "decode_style", None) in style_names:
                weights["decoder_style"] = {
                    name: float(name == decoder.decode_style) for name in style_names
                }
            query_probs = self.get_decoder_query_mode_probs()
            if query_probs is not None:
                weights["decoder_query_generator"] = dict(
                    zip(self.decoder_query_mode_names, query_probs.tolist())
                )
            weights.update(_component_weights(self.forecast_decoder, "decoder"))
            if hasattr(self.forecast_decoder, "memory_query_alphas"):
                probs = F.softmax(self.forecast_decoder.memory_query_alphas, dim=0)
                weights["decoder_memory_queries"] = {
                    str(name): float(weight.item())
                    for name, weight in zip(
                        getattr(self.forecast_decoder, "memory_query_options", []),
                        probs,
                    )
                }

        return weights
