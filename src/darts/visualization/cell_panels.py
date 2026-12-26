"""Matplotlib cell panels helpers for architecture diagrams."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from matplotlib.patches import Circle

from .drawing import (
    COLORS,
    _arrow,
    _container,
)


def _selected_edge_summary(selected_edges: Sequence[dict[str, Any]]) -> str:
    parts = []
    for edge_spec in sorted(
        selected_edges,
        key=lambda item: int(item.get("edge_idx", 0)),
    ):
        op_name = str(edge_spec.get("operation", "op"))
        weight = edge_spec.get("op_weight")
        weight_value = float(weight) if weight is not None else None
        weight_text = (
            f" w={weight_value:.3f}"
            if weight_value is not None and math.isfinite(weight_value)
            else ""
        )
        parts.append(
            f"E{int(edge_spec.get('edge_idx', 0))} "
            f"{int(edge_spec.get('source', 0))}->{int(edge_spec.get('target', 0))}: "
            f"{op_name}{weight_text}"
        )
    return " | ".join(parts)


def _draw_selected_operation_node_panel(
    ax,
    *,
    cell_x: float,
    cell_y: float,
    cell_w: float,
    cell_h: float,
    cell_spec: dict[str, Any],
    single_cell: bool,
) -> bool:
    selected_edges = sorted(
        cell_spec.get("selected_edges", []),
        key=lambda edge_spec: int(edge_spec.get("edge_idx", 0)),
    )
    if not selected_edges:
        return False

    max_target = max(int(edge_spec.get("target", 1)) for edge_spec in selected_edges)
    center_y = cell_y - 0.10
    usable_w = cell_w - (0.92 if single_cell else 1.10)
    input_x = cell_x - cell_w / 2 + (0.46 if single_cell else 0.55)
    output_x = input_x + usable_w
    span = output_x - input_x

    target_groups: dict[int, list[dict[str, Any]]] = {}
    for edge_spec in selected_edges:
        target_groups.setdefault(int(edge_spec.get("target", 1)), []).append(edge_spec)

    op_positions: dict[int, tuple[float, float]] = {}
    for target, target_edges in sorted(target_groups.items()):
        target_edges.sort(
            key=lambda edge_spec: (
                int(edge_spec.get("source", 0)),
                int(edge_spec.get("edge_idx", 0)),
            )
        )
        x_pos = input_x + span * (target / max(max_target + 1, 1))
        if len(target_edges) == 1:
            offsets = [0.0]
        else:
            step = min(0.62, 1.18 / max(len(target_edges) - 1, 1))
            offsets = [
                (len(target_edges) - 1) * step / 2 - idx * step
                for idx in range(len(target_edges))
            ]
        for edge_spec, offset in zip(target_edges, offsets, strict=False):
            op_positions[int(edge_spec.get("edge_idx", 0))] = (x_pos, center_y + offset)

    incoming_by_state: dict[int, list[dict[str, Any]]] = {}
    for edge_spec in selected_edges:
        incoming_by_state.setdefault(int(edge_spec.get("target", 0)), []).append(
            edge_spec
        )

    ax.add_patch(
        Circle(
            (input_x, center_y),
            0.12,
            facecolor="#FFFFFF",
            edgecolor=COLORS["block_border"],
            linewidth=1.0,
            zorder=5,
        )
    )
    ax.text(
        input_x,
        center_y + 0.18,
        "Input",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=COLORS["text"],
        zorder=6,
    )

    ax.add_patch(
        Circle(
            (output_x, center_y),
            0.12,
            facecolor="#FFFFFF",
            edgecolor=COLORS["block_border"],
            linewidth=1.0,
            zorder=5,
        )
    )
    ax.text(
        output_x,
        center_y + 0.18,
        "Cell out",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color=COLORS["text"],
        zorder=6,
    )

    def draw_conn(
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        color: str,
        dashed: bool = False,
        rad: float = 0.0,
        lw: float = 1.4,
        zorder: int = 3,
    ) -> None:
        ax.annotate(
            "",
            xy=(end[0] - 0.12, end[1]),
            xytext=(start[0] + 0.12, start[1]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=lw,
                mutation_scale=10,
                linestyle=(0, (3.0, 2.0)) if dashed else "-",
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=zorder,
        )

    for edge_spec in selected_edges:
        edge_idx = int(edge_spec.get("edge_idx", 0))
        source = int(edge_spec.get("source", 0))
        op_name = str(edge_spec.get("operation", "op"))
        color = _edge_op_color(op_name)
        op_pos = op_positions[edge_idx]
        if source == 0:
            sources = [(input_x, center_y)]
        else:
            sources = [
                op_positions[int(source_edge.get("edge_idx", 0))]
                for source_edge in incoming_by_state.get(source, [])
                if int(source_edge.get("edge_idx", 0)) in op_positions
            ]
        if not sources:
            sources = [(input_x, center_y)]

        for source_rank, source_pos in enumerate(sources):
            rad = 0.08 * (source_rank - (len(sources) - 1) / 2)
            draw_conn(
                source_pos,
                op_pos,
                color=color,
                dashed=op_name == "Identity",
                rad=rad,
                lw=1.4 if op_name == "Identity" else 2.1,
            )

    for edge_spec in incoming_by_state.get(max_target, []):
        edge_idx = int(edge_spec.get("edge_idx", 0))
        op_name = str(edge_spec.get("operation", "op"))
        if edge_idx not in op_positions:
            continue
        draw_conn(
            op_positions[edge_idx],
            (output_x, center_y),
            color=COLORS["arrow"],
            rad=0.05 * (edge_idx - len(selected_edges) / 2),
            lw=1.25,
            zorder=2,
        )

    for edge_spec in selected_edges:
        edge_idx = int(edge_spec.get("edge_idx", 0))
        op_name = str(edge_spec.get("operation", "op"))
        op_x, op_y = op_positions[edge_idx]
        color = _edge_op_color(op_name)
        ax.add_patch(
            Circle(
                (op_x, op_y),
                0.13,
                facecolor="#FFFFFF",
                edgecolor=color,
                linewidth=1.25,
                linestyle=(0, (3.0, 2.0)) if op_name == "Identity" else "-",
                zorder=5,
            )
        )
        weight = edge_spec.get("op_weight")
        weight_value = float(weight) if weight is not None else None
        weight_line = (
            f"w={weight_value:.3f}"
            if weight_value is not None and math.isfinite(weight_value)
            else None
        )
        label_lines = [f"E{edge_idx}", op_name]
        if weight_line:
            label_lines.append(weight_line)
        label_above = op_y >= center_y - 0.02
        label_x = op_x if label_above else op_x + 0.20
        label_y = op_y + 0.20 if label_above else op_y
        ax.text(
            label_x,
            label_y,
            "\n".join(label_lines),
            ha="center" if label_above else "left",
            va="bottom" if label_above else "center",
            fontsize=6.9,
            color=COLORS["text"],
            linespacing=1.0,
            bbox=dict(
                fc="#FFFFFF",
                ec="#D7DCE3",
                boxstyle="round,pad=0.18",
                lw=0.8,
            ),
            zorder=6,
        )

    ax.plot(
        [input_x + 0.10, output_x - 0.10],
        [center_y - 0.38, center_y - 0.38],
        color="#C7CCD3",
        lw=0.85,
        linestyle=(0, (2.0, 1.5)),
        zorder=2,
    )
    ax.text(
        (input_x + output_x) / 2,
        center_y - 0.52,
        "global residual",
        ha="center",
        va="center",
        fontsize=7.3,
        color=COLORS["dim_text"],
        zorder=3,
    )

    ops_text = ", ".join(cell_spec.get("selected_ops", [])) or "n/a"
    ax.text(
        cell_x,
        cell_y + cell_h / 2 - (0.16 if single_cell else 0.38),
        f"selected primitives: {ops_text}",
        ha="center",
        va="top",
        fontsize=7.6,
        color=COLORS["dim_text"],
        zorder=4,
    )
    return True


def _draw_darts_cell_panel(
    ax,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    cell_specs: Sequence[dict[str, Any]],
    heading: str | None = None,
):
    if not cell_specs:
        return

    if heading:
        ax.text(
            x,
            y + h / 2 + 0.28,
            heading,
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color=COLORS["text"],
            zorder=6,
        )
        ax.text(
            x,
            y + h / 2 + 0.10,
            "faint edges show the full cell DAG; saturated edges show the discretized selection",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=COLORS["dim_text"],
            zorder=6,
        )

    _container(
        ax,
        x,
        y,
        w,
        h,
        fc="#FBFBFC",
        lw=1.0,
        rounding=0.18,
        zorder=1,
    )

    inner_margin = 0.28
    gap = 0.34
    n_cells = max(len(cell_specs), 1)
    cell_w = (w - 2 * inner_margin - gap * (n_cells - 1)) / n_cells
    cell_h = h - 0.66
    left = x - w / 2 + inner_margin + cell_w / 2
    single_cell = n_cells == 1

    for idx, cell_spec in enumerate(cell_specs):
        cell_x = left + idx * (cell_w + gap)
        cell_y = y - 0.03
        if not single_cell:
            _container(
                ax,
                cell_x,
                cell_y,
                cell_w,
                cell_h,
                fc="#FFFFFF",
                lw=0.95,
                rounding=0.16,
                zorder=2,
            )
        if not single_cell:
            ax.text(
                cell_x,
                cell_y + cell_h / 2 - 0.16,
                f"Cell {cell_spec['cell_idx']}",
                ha="center",
                va="top",
                fontsize=10.4,
                fontweight="bold",
                color=COLORS["text"],
                zorder=6,
            )

        if _draw_selected_operation_node_panel(
            ax,
            cell_x=cell_x,
            cell_y=cell_y,
            cell_w=cell_w,
            cell_h=cell_h,
            cell_spec=cell_spec,
            single_cell=single_cell,
        ):
            continue

        num_nodes = int(cell_spec.get("num_nodes", 0))
        internal_nodes = max(num_nodes - 1, 1)
        node_roles = {
            int(role["node_idx"]): role for role in cell_spec.get("node_roles", [])
        }
        node_labels = ["Node 0"]
        node_sublabels = [None]
        for node_idx in range(1, num_nodes):
            role = node_roles.get(node_idx, {})
            role_label = str(role.get("label") or "hidden")
            node_labels.append(f"Node {node_idx}")
            node_sublabels.append(
                role_label
                if role.get("sublabel") is None
                else f"{role_label}\n{role.get('sublabel')}"
            )
        node_labels.append("Cell out")
        node_sublabels.append(None)
        n_positions = len(node_labels)
        usable_w = cell_w - (0.92 if single_cell else 1.10)
        x0 = cell_x - cell_w / 2 + (0.46 if single_cell else 0.55)
        x_positions = [
            x0 + usable_w * (i / max(n_positions - 1, 1)) for i in range(n_positions)
        ]

        center_y = cell_y - 0.12
        spread = min(0.48, 0.20 * max(internal_nodes - 1, 0))
        y_positions = [center_y]
        for i in range(internal_nodes):
            if internal_nodes == 1:
                yi = center_y
            else:
                frac = i / max(internal_nodes - 1, 1)
                yi = center_y + spread * (0.5 - frac)
            y_positions.append(yi)
        y_positions.append(center_y)

        for node_idx in range(1, num_nodes):
            for input_idx in range(node_idx):
                x1, y1 = x_positions[input_idx], y_positions[input_idx]
                x2, y2 = x_positions[node_idx], y_positions[node_idx]
                rad = 0.06 * (node_idx - input_idx)
                ax.annotate(
                    "",
                    xy=(x2 - 0.10, y2),
                    xytext=(x1 + 0.10, y1),
                    arrowprops=dict(
                        arrowstyle="-",
                        color="#D0D4DA",
                        lw=0.9,
                        mutation_scale=8,
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=2,
                )

        edges_by_target: dict[int, list[dict[str, Any]]] = {}
        for edge_spec in cell_spec.get("selected_edges", []):
            edges_by_target.setdefault(int(edge_spec["target"]), []).append(edge_spec)

        selected_non_identity = [
            edge_spec
            for edge_spec in cell_spec.get("selected_edges", [])
            if edge_spec.get("operation") != "Identity"
        ]
        non_identity_ops_by_target = {
            target: {
                str(edge_spec["operation"])
                for edge_spec in target_edges
                if edge_spec.get("operation") != "Identity"
            }
            for target, target_edges in edges_by_target.items()
        }

        for target, target_edges in sorted(edges_by_target.items()):
            target_edges.sort(key=lambda edge_spec: edge_spec["source"])
            for edge_rank, edge_spec in enumerate(target_edges):
                src_idx = int(edge_spec["source"])
                dst_idx = int(edge_spec["target"])
                x1, y1 = x_positions[src_idx], y_positions[src_idx]
                x2, y2 = x_positions[dst_idx], y_positions[dst_idx]
                color = _edge_op_color(str(edge_spec["operation"]))
                lw = 1.2 + 1.8 * float(edge_spec.get("importance", 0.5))
                rad = 0.06 * (dst_idx - src_idx) + 0.03 * (
                    edge_rank - (len(target_edges) - 1) / 2
                )
                ax.annotate(
                    "",
                    xy=(x2 - 0.11, y2),
                    xytext=(x1 + 0.11, y1),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=lw,
                        mutation_scale=10,
                        linestyle=(0, (3.0, 2.0))
                        if edge_spec["operation"] == "Identity"
                        else "-",
                        connectionstyle=f"arc3,rad={rad}",
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=3,
                )

                role = node_roles.get(dst_idx, {})
                target_non_identity_ops = non_identity_ops_by_target.get(dst_idx, set())
                show_edge_label = edge_spec["operation"] != "Identity" and (
                    len(target_non_identity_ops) > 1
                    or str(role.get("label") or "") != str(edge_spec["operation"])
                )

                if show_edge_label:
                    mid_x = (x1 + x2) / 2
                    mid_y = (y1 + y2) / 2
                    dx = x2 - x1
                    dy = y2 - y1
                    edge_len = max((dx * dx + dy * dy) ** 0.5, 1e-6)
                    normal_x = -dy / edge_len
                    normal_y = dx / edge_len
                    curve_sign = 1.0 if rad >= 0 else -1.0
                    offset = 0.10 * (edge_rank - (len(target_edges) - 1) / 2)
                    label_lift = 0.18 + 0.45 * abs(rad)
                    mid_x += curve_sign * normal_x * label_lift
                    mid_y += curve_sign * normal_y * label_lift + offset
                    edge_label = str(edge_spec["operation"])
                    if edge_spec.get("op_weight") is not None:
                        edge_label = (
                            f"{edge_label}\nw={float(edge_spec['op_weight']):.3f}"
                        )
                    ax.text(
                        mid_x,
                        mid_y,
                        edge_label,
                        ha="center",
                        va="center",
                        fontsize=6.8,
                        color=COLORS["text"],
                        linespacing=1.0,
                        bbox=dict(
                            fc="#FFFFFF",
                            ec=color,
                            boxstyle="round,pad=0.18",
                            lw=0.85,
                        ),
                        zorder=4,
                    )

        last_internal_idx = max(1, n_positions - 2)
        _arrow(
            ax,
            x_positions[last_internal_idx] + 0.12,
            y_positions[last_internal_idx],
            x_positions[-1] - 0.12,
            y_positions[-1],
            lw=1.35,
            color=COLORS["arrow"],
            zorder=3,
        )
        ax.plot(
            [x_positions[0] + 0.10, x_positions[-1] - 0.10],
            [y_positions[0] - 0.22, y_positions[-1] - 0.22],
            color="#C7CCD3",
            lw=0.85,
            linestyle=(0, (2.0, 1.5)),
            zorder=2,
        )
        ax.text(
            (x_positions[0] + x_positions[-1]) / 2,
            center_y - 0.36,
            "global residual",
            ha="center",
            va="center",
            fontsize=7.3,
            color=COLORS["dim_text"],
            zorder=3,
        )

        for node_x, node_y, node_label, node_sublabel in zip(
            x_positions,
            y_positions,
            node_labels,
            node_sublabels,
            strict=False,
        ):
            is_cell_out = node_label == "Cell out"
            is_input_node = node_label == "Node 0"
            is_terminal = is_input_node or is_cell_out
            ax.add_patch(
                Circle(
                    (node_x, node_y),
                    0.12 if is_terminal else 0.105,
                    facecolor="#FFFFFF" if is_terminal else "#F5F7FA",
                    edgecolor=COLORS["block_border"],
                    linewidth=1.0,
                    zorder=5,
                )
            )
            if is_terminal:
                terminal_sublabel = "input" if is_input_node else None
                label_text = (
                    node_label
                    if terminal_sublabel is None
                    else f"{node_label}\n{terminal_sublabel}"
                )
                ax.text(
                    node_x,
                    node_y + 0.18,
                    label_text,
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=COLORS["text"],
                    linespacing=1.05,
                    zorder=6,
                )
            else:
                label_lines = [str(node_label)]
                if node_sublabel:
                    label_lines.append(str(node_sublabel))
                ax.text(
                    node_x,
                    node_y + 0.20,
                    "\n".join(label_lines),
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    color=COLORS["text"],
                    linespacing=1.05,
                    bbox=dict(
                        fc="#FFFFFF",
                        ec="#D7DCE3",
                        boxstyle="round,pad=0.18",
                        lw=0.8,
                    ),
                    zorder=6,
                )

        ops_text = ", ".join(cell_spec.get("selected_ops", [])) or "n/a"
        ax.text(
            cell_x,
            cell_y + cell_h / 2 - (0.16 if single_cell else 0.38),
            f"selected primitives: {ops_text}",
            ha="center",
            va="top",
            fontsize=7.6,
            color=COLORS["dim_text"],
            zorder=4,
        )
        edge_summary = _selected_edge_summary(cell_spec.get("selected_edges", []))
        if edge_summary:
            ax.text(
                cell_x,
                cell_y - cell_h / 2 + 0.26,
                edge_summary,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=COLORS["text"],
                bbox=dict(
                    fc="#FFFFFF",
                    ec="#D7DCE3",
                    boxstyle="round,pad=0.22",
                    lw=0.8,
                ),
                zorder=6,
            )

        if not selected_non_identity:
            ax.text(
                cell_x,
                center_y + 0.48,
                "identity-dominant selection",
                ha="center",
                va="center",
                fontsize=7.8,
                color=COLORS["dim_text"],
                bbox=dict(
                    fc="#F7F8FA",
                    ec="#C7CCD3",
                    boxstyle="round,pad=0.20",
                    lw=0.8,
                ),
                zorder=4,
            )


def _edge_op_color(op_name: str) -> str:
    if op_name == "Identity":
        return "#9AA0A6"
    if op_name in {"TimeConv", "TCN", "ConvMixer", "MultiScaleConv", "PyramidConv"}:
        return COLORS["accent"]
    if op_name in {"Fourier", "Wavelet"}:
        return "#6B8E23"
    return COLORS["text"]
