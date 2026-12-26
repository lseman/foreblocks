"""Diversity-aware discretization shared by export and visualization."""

import math

import torch
from torch import nn

from .genotype import CellGenotype, EdgeGenotype, _edge_endpoints


def _edge_selection_weights(edge):
    if hasattr(edge, "operation_probabilities"):
        return edge.operation_probabilities().detach().cpu()
    if hasattr(edge, "_get_weights") and hasattr(edge, "ops"):
        try:
            routed = edge._get_weights(top_k=None)
            if routed:
                weights = torch.zeros(
                    len(edge.ops),
                    device=routed[0][1].device,
                    dtype=routed[0][1].dtype,
                )
                for op_idx, weight in routed:
                    weights[op_idx] = weight
                weights = weights.detach().cpu()
                total = weights.sum()
                if total > 0:
                    weights = weights / total.clamp_min(1e-8)
                    return weights
        except Exception:
            pass

    if hasattr(edge, "get_alphas"):
        return edge.get_alphas(detach=True).cpu()

    return None


def _assign_cell_edges_with_diversity(
    cell: nn.Module,
    edge_weight_list: list[torch.Tensor | None],
    edge_importance: list[float] | None = None,
) -> tuple[list[int], dict[str, int]]:
    """
    Diversity-aware edge assignment:
    1) first cover a target number of unique ops inside the cell
    2) then fill remaining edges with repetition penalties
    """
    n_edges = len(getattr(cell, "edges", []))
    if n_edges == 0:
        return [], {}
    if edge_importance is None or len(edge_importance) != n_edges:
        edge_importance = [1.0] * n_edges

    assignments: list[int | None] = [None] * n_edges
    op_counts_by_name: dict[str, int] = {}
    used_unique_ops = set()

    # Estimate available operation names for target diversity sizing.
    available_names = set()
    for edge in cell.edges:
        edge_names = getattr(edge, "available_ops", None)
        if edge_names is not None:
            available_names.update(edge_names)

    unique_pool = [name for name in available_names if name != "Identity"]
    pool_size = len(unique_pool) if len(unique_pool) > 0 else len(available_names)

    # Target unique ops: use a sub-linear scaling that avoids over-diversifying
    # small cells (where n_edges=2 forces 100% unique) and under-diversifying
    # large cells (where n_edges=12 only gets 6 unique).
    # Formula: sqrt(pool_size) clamped to [2, n_edges], giving ~3 for
    # small cells and ~5 for medium cells.
    target_unique = min(
        max(2, int(math.sqrt(pool_size))),
        max(pool_size, 1),
        n_edges,
    )
    # But never more than 70% of edges (reserve room for repetition).
    target_unique = min(target_unique, max(2, int(n_edges * 0.7)))

    # Pass 1: cover unique operations with highest-confidence (edge, op) pairs.
    candidates = []
    for edge_idx, weights in enumerate(edge_weight_list):
        if weights is None or weights.numel() == 0:
            continue
        for op_idx, w in enumerate(weights):
            score = float(w.item()) * (0.65 + 0.35 * float(edge_importance[edge_idx]))
            candidates.append((score, edge_idx, int(op_idx)))
    candidates.sort(key=lambda x: x[0], reverse=True)

    for raw_score, edge_idx, op_idx in candidates:
        if len(used_unique_ops) >= target_unique:
            break
        if assignments[edge_idx] is not None:
            continue
        edge = cell.edges[edge_idx]
        op_name = edge.available_ops[op_idx]
        if op_name in used_unique_ops:
            continue
        if op_name == "Identity" and len(used_unique_ops) < max(target_unique - 1, 1):
            continue

        assignments[edge_idx] = op_idx
        used_unique_ops.add(op_name)
        op_counts_by_name[op_name] = op_counts_by_name.get(op_name, 0) + 1

    # Pass 2: fill remaining edges with repetition-aware penalties.
    remaining_edges = [idx for idx in range(n_edges) if assignments[idx] is None]
    # Prefer to place higher-confidence undecided edges first.
    remaining_edges.sort(
        key=lambda e_idx: (
            float(edge_weight_list[e_idx].max().item()) * float(edge_importance[e_idx])
            if edge_weight_list[e_idx] is not None
            and edge_weight_list[e_idx].numel() > 0
            else -1e9
        ),
        reverse=True,
    )

    # Max copies per op: divide edges evenly across unique ops, with a
    # floor of 1 so every op gets at least one chance.
    max_per_op = max(1, int(math.ceil(n_edges / max(target_unique, 1))))
    repeat_penalty = 0.30
    identity_extra_penalty = 0.40

    for edge_idx in remaining_edges:
        edge = cell.edges[edge_idx]
        weights = edge_weight_list[edge_idx]
        if weights is None or weights.numel() == 0:
            chosen_idx = 0
        else:
            adjusted = weights.clone()
            for op_idx, op_name in enumerate(edge.available_ops):
                count = op_counts_by_name.get(op_name, 0)
                penalty = repeat_penalty * float(count)
                if op_name == "Identity":
                    penalty += identity_extra_penalty * float(count)
                    if float(edge_importance[edge_idx]) < 0.35:
                        penalty -= 0.15
                adjusted[op_idx] = adjusted[op_idx] - penalty

            ranked = torch.argsort(adjusted, descending=True).tolist()
            chosen_idx = int(ranked[0])
            for candidate_idx in ranked:
                candidate_name = edge.available_ops[int(candidate_idx)]
                c = op_counts_by_name.get(candidate_name, 0)
                if c < max_per_op or int(candidate_idx) == ranked[0]:
                    chosen_idx = int(candidate_idx)
                    break

        assignments[edge_idx] = chosen_idx
        chosen_name = edge.available_ops[chosen_idx]
        op_counts_by_name[chosen_name] = op_counts_by_name.get(chosen_name, 0) + 1

    # Pass 3: hard cap repeated operations per cell by reassigning the weakest
    # edges first to their best alternatives.
    # Max repeat should not exceed max_per_op and should scale with target_unique.
    max_repeat = min(max_per_op, max(1, int(math.ceil(n_edges * 0.5))))
    for _ in range(n_edges * 2):
        changed = False
        by_freq = sorted(op_counts_by_name.items(), key=lambda kv: kv[1], reverse=True)
        for op_name, count in by_freq:
            if count <= max_repeat:
                continue

            holders = []
            for edge_idx, op_idx in enumerate(assignments):
                if op_idx is None:
                    continue
                edge = cell.edges[edge_idx]
                chosen_name = edge.available_ops[int(op_idx)]
                if chosen_name != op_name:
                    continue

                weights = edge_weight_list[edge_idx]
                confidence = (
                    float(weights[int(op_idx)].item())
                    if weights is not None and weights.numel() > int(op_idx)
                    else -1e9
                )
                holders.append(
                    (confidence * float(edge_importance[edge_idx]), edge_idx)
                )

            holders.sort(key=lambda x: x[0])
            replaced = False
            for _, edge_idx in holders:
                edge = cell.edges[edge_idx]
                weights = edge_weight_list[edge_idx]
                if weights is None or weights.numel() == 0:
                    ranked = list(range(len(edge.available_ops)))
                else:
                    ranked = torch.argsort(weights, descending=True).tolist()

                for cand_idx in ranked:
                    cand_idx = int(cand_idx)
                    cand_name = edge.available_ops[cand_idx]
                    if cand_name == op_name:
                        continue
                    cand_count = op_counts_by_name.get(cand_name, 0)
                    if cand_count >= max_repeat:
                        continue
                    if (
                        cand_name == "Identity"
                        and float(edge_importance[edge_idx]) > 0.65
                    ):
                        continue

                    old_idx = int(assignments[edge_idx])
                    old_name = edge.available_ops[old_idx]
                    assignments[edge_idx] = cand_idx

                    op_counts_by_name[old_name] = op_counts_by_name.get(old_name, 1) - 1
                    if op_counts_by_name[old_name] <= 0:
                        op_counts_by_name.pop(old_name, None)
                    op_counts_by_name[cand_name] = cand_count + 1
                    replaced = True
                    changed = True
                    break

                if replaced:
                    break

        if not changed:
            break

    final_assignments = [int(a) if a is not None else 0 for a in assignments]
    return final_assignments, op_counts_by_name


def _select_cell(cell_idx: int, cell: nn.Module) -> CellGenotype:
    edge_weights = [_edge_selection_weights(edge) for edge in cell.edges]
    edge_importance = None
    edge_logits = None
    if (
        hasattr(cell, "edge_importance")
        and cell.edge_importance is not None
        and len(cell.edge_importance) == len(cell.edges)
    ):
        with torch.no_grad():
            logits = cell.edge_importance.detach().cpu()
            edge_logits = logits.tolist()
            edge_importance = torch.sigmoid(logits).tolist()
    selected_indices, op_counts = _assign_cell_edges_with_diversity(
        cell, edge_weights, edge_importance=edge_importance
    )

    edges = []
    for edge_idx, edge in enumerate(cell.edges):
        top_op_idx = selected_indices[edge_idx]
        weights = edge_weights[edge_idx]
        confidence = (
            float(weights[top_op_idx].item())
            if weights is not None and weights.numel() > top_op_idx
            else float("nan")
        )
        source, target = _edge_endpoints(edge_idx)
        edges.append(
            EdgeGenotype(
                edge_idx=edge_idx,
                source=source,
                target=target,
                # Registry name, so build_op can reconstruct the op.
                operation=edge.available_ops[top_op_idx],
                op_weight=confidence if math.isfinite(confidence) else None,
                importance_logit=edge_logits[edge_idx]
                if edge_logits is not None
                else None,
                importance=(
                    float(edge_importance[edge_idx])
                    if edge_importance is not None
                    else 1.0
                ),
            )
        )
    return CellGenotype(
        cell_idx=cell_idx,
        num_nodes=int(getattr(cell, "num_nodes", 0)),
        edges=edges,
        op_distribution=dict(op_counts),
    )


@torch.no_grad()
def select_cell(cell_idx, cell):
    """Read a single searched cell without sampling or changing training flags."""
    states = [(m, m.training) for m in cell.modules()]
    try:
        cell.eval()
        return _select_cell(cell_idx, cell)
    finally:
        for module, training in states:
            module.training = training
