"""Extract transformer and cell descriptions independently of rendering."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from darts.config import DEFAULT_OP_FAMILIES

from ..architecture.darts.cell_selection import select_cell
from ..architecture.darts.genotype import _edge_endpoints


def _best_choice(weights: Any, default: str = "unknown") -> str:
    if not isinstance(weights, dict) or not weights:
        return default
    return str(max(weights.items(), key=lambda item: float(item[1]))[0])


def _top_level_transformer(module_obj: Any):
    if module_obj is None:
        return None
    return (
        getattr(module_obj, "transformer", None)
        or getattr(module_obj, "rnn", None)
        or module_obj
    )


def extract_selected_transformer_spec(model: Any) -> dict[str, Any]:
    weights = {}
    getter = getattr(model, "get_operation_weights", None)
    if callable(getter):
        try:
            weights = getter() or {}
        except Exception:
            weights = {}

    arch_mode = str(getattr(model, "arch_mode", "unknown"))
    enc_wrapper = getattr(model, "forecast_encoder", None)
    dec_wrapper = getattr(model, "forecast_decoder", None)
    enc = _top_level_transformer(enc_wrapper)
    dec = _top_level_transformer(dec_wrapper)

    encoder_spec = None
    if enc_wrapper is not None:
        encoder_spec = {
            "num_layers": int(getattr(enc, "num_layers", 1))
            if enc is not None
            else None,
            "tokenizer": _best_choice(
                weights.get("encoder_tokenizer"),
                default=getattr(
                    enc_wrapper,
                    "patching_mode",
                    getattr(enc, "patching_mode", "direct"),
                ),
            ),
            "self_attention": _best_choice(
                weights.get("encoder_self_attention"),
                default=getattr(
                    enc_wrapper,
                    "self_attention_type",
                    getattr(enc, "self_attention_type", "unknown"),
                ),
            ),
            "self_position": _best_choice(
                weights.get("encoder_attention_position"),
                default=getattr(
                    enc_wrapper,
                    "self_attention_position_mode",
                    getattr(enc, "self_attention_position_mode", "unknown"),
                ),
            ),
            "ffn": _best_choice(
                weights.get("encoder_ffn"),
                default=getattr(
                    enc_wrapper, "ffn_mode", getattr(enc, "ffn_variant", "unknown")
                ),
            ),
        }

    decoder_spec = None
    if dec_wrapper is not None:
        decoder_spec = {
            "num_layers": int(getattr(dec, "num_layers", 1))
            if dec is not None
            else None,
            "style": _best_choice(
                weights.get("decoder_style"),
                default=getattr(dec_wrapper, "decode_style", "autoregressive"),
            ),
            "query_mode": _best_choice(
                weights.get("decoder_query_generator"),
                default=getattr(model, "decoder_query_mode", "unknown"),
            ),
            "self_attention": _best_choice(
                weights.get("decoder_self_attention"),
                default=getattr(
                    dec_wrapper,
                    "self_attention_type",
                    getattr(dec, "self_attention_type", "unknown"),
                ),
            ),
            "self_position": _best_choice(
                weights.get("decoder_attention_position"),
                default=getattr(
                    dec_wrapper,
                    "self_attention_position_mode",
                    getattr(dec, "self_attention_position_mode", "unknown"),
                ),
            ),
            "cross_attention": _best_choice(
                weights.get("decoder_cross_attention"),
                default=getattr(
                    dec_wrapper,
                    "cross_attention_type",
                    getattr(dec, "cross_attention_type", "none"),
                ),
            ),
            "cross_position": _best_choice(
                weights.get("decoder_cross_attention_position"),
                default=getattr(
                    dec_wrapper,
                    "cross_attention_position_mode",
                    getattr(dec, "cross_attention_position_mode", "unknown"),
                ),
            ),
            "ffn": _best_choice(
                weights.get("decoder_ffn"),
                default=getattr(
                    dec_wrapper, "ffn_mode", getattr(dec, "ffn_variant", "unknown")
                ),
            ),
            "memory_queries": _best_choice(
                weights.get("decoder_memory_queries"),
                default="unknown",
            ),
        }

    return {
        "arch_mode": arch_mode,
        "tie_encoder_decoder_arch": bool(
            getattr(model, "tie_encoder_decoder_arch", False)
        ),
        "encoder": encoder_spec,
        "decoder": decoder_spec,
    }


def _safe_float_list(value: Any) -> list[float]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        data = value.tolist()
        if isinstance(data, list):
            return [float(v) for v in data]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return []


def _fixed_edge_operation_name(edge: Any) -> str | None:
    op = getattr(edge, "op", None)
    if op is None:
        return None
    class_name = type(op).__name__
    if class_name.endswith("Op"):
        class_name = class_name[:-2]
    return class_name or None


_OP_TO_FAMILY = {
    op_name: family_name
    for family_name, ops in DEFAULT_OP_FAMILIES.items()
    for op_name in ops
}


def _family_display_name(family_name: str | None) -> str | None:
    if not family_name:
        return None
    mapping = {
        "conv": "Convolutional",
        "frequency": "Frequency",
        "attention": "Attention",
        "mlp": "MLP",
    }
    return mapping.get(family_name, str(family_name).title())


def _node_role_from_edges(
    target_idx: int,
    target_edges: Sequence[dict[str, Any]],
) -> tuple[str, str | None]:
    non_identity_ops = []
    for edge_spec in target_edges:
        op_name = str(edge_spec.get("operation", "Identity"))
        if op_name != "Identity" and op_name not in non_identity_ops:
            non_identity_ops.append(op_name)

    if not non_identity_ops:
        return f"Skip node {target_idx}", "identity"

    families = []
    for op_name in non_identity_ops:
        family_name = _family_display_name(_OP_TO_FAMILY.get(op_name))
        if family_name and family_name not in families:
            families.append(family_name)

    if len(non_identity_ops) == 1:
        sublabel = families[0] if families else None
        return non_identity_ops[0], sublabel

    if len(families) == 1:
        return f"{families[0]} node", ", ".join(non_identity_ops)

    return f"Mixed node {target_idx}", ", ".join(non_identity_ops)


def _cell_spec(cell_idx, num_nodes, selected_edges):
    selected_edges.sort(
        key=lambda edge_spec: (edge_spec["target"], edge_spec["source"])
    )
    node_roles = []
    for node_idx in range(1, num_nodes):
        incoming = [edge for edge in selected_edges if edge["target"] == node_idx]
        label, sublabel = _node_role_from_edges(node_idx, incoming)
        node_roles.append(
            {
                "node_idx": node_idx,
                "label": label,
                "sublabel": sublabel,
            }
        )
    return {
        "cell_idx": cell_idx,
        "num_nodes": num_nodes,
        "selected_edges": selected_edges,
        "selected_ops": sorted({edge["operation"] for edge in selected_edges}),
        "node_roles": node_roles,
    }


def extract_logged_cell_specs(model: Any, log_text: str) -> list[dict[str, Any]]:
    pattern = re.compile(
        r"Cell\s+(?P<cell>\d+),\s+Edge\s+(?P<edge>\d+):\s+(?P<op>[A-Za-z0-9_]+)Op(?:\s+\(weight:\s*(?P<weight>[-+]?[0-9]*\.?[0-9]+)\))?"
    )
    matches = list(pattern.finditer(log_text or ""))
    if not matches:
        return []

    cells = list(getattr(model, "cells", []) or [])
    grouped: dict[int, list[dict[str, Any]]] = {}
    for match in matches:
        cell_idx = int(match.group("cell"))
        edge_idx = int(match.group("edge"))
        if cells and cell_idx >= len(cells):
            continue

        source, target = _edge_endpoints(edge_idx)

        weight_str = match.group("weight")
        grouped.setdefault(cell_idx, []).append(
            {
                "edge_idx": edge_idx,
                "source": source,
                "target": target,
                "operation": match.group("op"),
                "op_weight": float(weight_str) if weight_str is not None else None,
                "importance": 1.0,
            }
        )

    specs: list[dict[str, Any]] = []
    for cell_idx, selected_edges in sorted(grouped.items()):
        cell = cells[cell_idx] if cell_idx < len(cells) else None
        inferred_num_nodes = (
            max(int(edge_spec["target"]) for edge_spec in selected_edges) + 1
        )
        num_nodes = int(getattr(cell, "num_nodes", 0) or inferred_num_nodes)
        specs.append(_cell_spec(cell_idx, num_nodes, selected_edges))
    return specs


def extract_selected_cell_specs(model: Any) -> list[dict[str, Any]]:
    cells = list(getattr(model, "cells", []) or [])
    if not cells:
        return []

    specs: list[dict[str, Any]] = []
    for cell_idx, cell in enumerate(cells):
        num_nodes = int(getattr(cell, "num_nodes", 0) or 0)
        if num_nodes < 2:
            continue

        stored_selected_edges = getattr(cell, "selected_edge_specs", None)
        if stored_selected_edges:
            selected_edges = [
                {
                    "edge_idx": int(edge_spec.get("edge_idx", idx)),
                    "source": int(edge_spec["source"]),
                    "target": int(edge_spec["target"]),
                    "operation": str(edge_spec["operation"]),
                    "op_weight": edge_spec.get("op_weight"),
                    "importance": float(edge_spec.get("importance", 1.0)),
                }
                for idx, edge_spec in enumerate(stored_selected_edges)
                if "source" in edge_spec
                and "target" in edge_spec
                and "operation" in edge_spec
            ]

        elif any(hasattr(edge, "available_ops") for edge in cell.edges):
            choices = select_cell(cell_idx, cell)
            selected_edges = [
                dict(
                    edge_idx=e.edge_idx,
                    source=e.source,
                    target=e.target,
                    operation=e.operation,
                    op_weight=e.op_weight,
                    importance=e.importance,
                )
                for e in choices.edges
            ]
        else:
            importance = getattr(cell, "edge_importance", None)
            values = (
                _safe_float_list(importance.sigmoid()) if importance is not None else []
            )
            selected_edges = []
            for idx, edge in enumerate(cell.edges):
                name = _fixed_edge_operation_name(edge)
                if name is None:
                    continue
                source, target = _edge_endpoints(idx)
                selected_edges.append(
                    dict(
                        edge_idx=idx,
                        source=source,
                        target=target,
                        operation=name,
                        op_weight=None,
                        importance=values[idx] if idx < len(values) else 1.0,
                    )
                )
        specs.append(_cell_spec(cell_idx, num_nodes, selected_edges))
    return specs
