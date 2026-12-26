"""Matplotlib drawing helpers for architecture diagrams."""

from __future__ import annotations

from typing import Any

from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path

COLORS = {
    "page_bg": "#FFFFFF",
    "model_bg": "#F5F5F7",
    "stack_bg": "#E8CAD8",
    "inner_group_bg": "#E8CAD8",
    "zoom_bg": "#F4F4F6",
    "embedding": "#FCFCFD",
    "tokenizer": "#FCFCFD",
    "query_input": "#FCFCFD",
    "memory": "#FCFCFD",
    "norm": "#FCFCFD",
    "self_attn": "#6D7280",
    "cross_attn": "#FCFCFD",
    "linear_attn": "#D8DFF4",
    "feedforward": "#FCFCFD",
    "moe": "#FCFCFD",
    "swiglu": "#FCFCFD",
    "geglu": "#FCFCFD",
    "output": "#FCFCFD",
    "add": "#FFFFFF",
    "generic": "#FCFCFD",
    "block_border": "#202124",
    "text": "#202124",
    "dim_text": "#5F6368",
    "accent": "#B4235D",
    "arrow": "#202124",
    "residual": "#202124",
    "cross_arrow": "#202124",
}

_TYPE_COLOR = {
    "embedding": COLORS["embedding"],
    "tokenizer": COLORS["tokenizer"],
    "query_input": COLORS["query_input"],
    "memory": COLORS["memory"],
    "rmsnorm": COLORS["norm"],
    "layernorm": COLORS["norm"],
    "norm": COLORS["norm"],
    "self_attn": COLORS["self_attn"],
    "sdp": COLORS["self_attn"],
    "mha": COLORS["self_attn"],
    "gated_attn": COLORS["self_attn"],
    "probsparse": COLORS["self_attn"],
    "cosine": COLORS["self_attn"],
    "local": COLORS["self_attn"],
    "linear_attn": COLORS["linear_attn"],
    "deltanet": COLORS["linear_attn"],
    "linear": COLORS["generic"],
    "cross_attn": COLORS["cross_attn"],
    "feedforward": COLORS["feedforward"],
    "ffn": COLORS["feedforward"],
    "swiglu": COLORS["swiglu"],
    "geglu": COLORS["geglu"],
    "moe": COLORS["moe"],
    "output": COLORS["output"],
    "add": COLORS["add"],
}

_TYPE_NAME = {
    "embedding": "Token embedding layer",
    "tokenizer": "Tokenizer",
    "query_input": "Decoder queries",
    "memory": "Memory pool",
    "rmsnorm": "RMSNorm",
    "layernorm": "LayerNorm",
    "norm": "Norm",
    "self_attn": "Self-attention",
    "sdp": "SDP attention",
    "mha": "Masked multi-head\nattention",
    "gated_attn": "Gated attention",
    "linear_attn": "Linear attention",
    "deltanet": "DeltaNet",
    "probsparse": "ProbSparse attention",
    "cosine": "Cosine attention",
    "local": "Local attention",
    "cross_attn": "Cross-attention",
    "feedforward": "Feed forward",
    "ffn": "Feed forward",
    "swiglu": "Feed forward",
    "geglu": "Feed forward",
    "moe": "MoE feed forward",
    "output": "Linear output layer",
    "linear": "Linear layer",
    "add": "+",
}


def _color(t: str) -> str:
    return _TYPE_COLOR.get(t.lower(), COLORS["generic"])


def _name(t: str, override: str | None = None) -> str:
    return override or _TYPE_NAME.get(t.lower(), t)


# -----------------------------------------------------------------------------
# Primitive helpers
# -----------------------------------------------------------------------------


def _container(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    label: str | None = None,
    fc: str = "#FFFFFF",
    ec: str | None = None,
    lw: float = 1.4,
    dashed: bool = False,
    label_size: float = 12,
    label_weight: str = "bold",
    rounding: float = 0.26,
    zorder: int = 1,
):
    ec = ec or COLORS["block_border"]
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=(0, (2.0, 1.5)) if dashed else "-",
        zorder=zorder,
    )
    ax.add_patch(patch)

    if label:
        ax.text(
            x,
            y + h / 2 + 0.20,
            label,
            ha="center",
            va="bottom",
            fontsize=label_size,
            fontweight=label_weight,
            color=COLORS["text"],
            zorder=zorder + 1,
        )
    return patch


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    color: str,
    *,
    fontsize: float = 9.0,
    radius: float = 0.10,
    sublabel: str | None = None,
    ec: str | None = None,
    text_color: str | None = None,
    fontweight: str = "normal",
    zorder: int = 3,
):
    ec = ec or COLORS["block_border"]
    text_color = text_color or COLORS["text"]
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=color,
        zorder=zorder,
    )
    ax.add_patch(patch)

    ty = y + (0.06 if sublabel else 0.0)
    ax.text(
        x,
        ty,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        fontweight=fontweight,
        zorder=zorder + 1,
    )
    if sublabel:
        ax.text(
            x,
            y - 0.14,
            sublabel,
            ha="center",
            va="center",
            fontsize=max(7.3, fontsize - 1.5),
            color=COLORS["dim_text"],
            style="italic",
            zorder=zorder + 1,
        )


def _plus(ax, x: float, y: float, r: float = 0.14):
    c = Circle(
        (x, y),
        r,
        facecolor="white",
        edgecolor=COLORS["block_border"],
        linewidth=1.1,
        zorder=5,
    )
    ax.add_patch(c)
    ax.text(
        x,
        y,
        "+",
        ha="center",
        va="center",
        fontsize=12,
        color=COLORS["text"],
        fontweight="normal",
        zorder=5,
    )


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str | None = None,
    lw: float = 1.4,
    zorder: int = 2,
):
    color = color or COLORS["arrow"]
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=12,
            connectionstyle="arc3,rad=0",
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def _residual_skip(
    ax,
    x_right: float,
    rx: float,
    y_start: float,
    y_end: float,
    plus_r: float,
):
    c = COLORS["residual"]
    lw = 1.4
    ax.plot([x_right, rx], [y_start, y_start], color=c, lw=lw, zorder=2)
    ax.plot([rx, rx], [y_start, y_end], color=c, lw=lw, zorder=2)
    ax.annotate(
        "",
        xy=(x_right - plus_r, y_end),
        xytext=(rx, y_end),
        arrowprops=dict(
            arrowstyle="-|>",
            color=c,
            lw=lw,
            mutation_scale=12,
            connectionstyle="arc3,rad=0",
        ),
        zorder=3,
    )


def _curly_brace(
    ax,
    x: float,
    y0: float,
    y1: float,
    *,
    width: float = 0.16,
    lw: float = 1.6,
    color: str | None = None,
    facing: str = "right",
    zorder: int = 3,
):
    """
    Vertical curly brace between y0 and y1.

    facing='right' -> looks like {
    facing='left'  -> looks like }

    Continuous symmetric brace with inward-curved top and bottom tips.
    """
    color = color or COLORS["text"]
    if y1 < y0:
        y0, y1 = y1, y0

    dy = y1 - y0
    mid = 0.5 * (y0 + y1)
    s = 1.0 if facing == "right" else -1.0
    w = width * s

    verts = [
        # start at top inner tip
        (x + 0.6 * w, y0 + 0.1),
        # top inward hook -> shoulder
        (x + 0.02 * w, y0 + 0.015 * dy + 0.2),
        (x + 0.00 * w, y0 + 0.060 * dy + 0.2),
        (x + 0.00 * w, y0 + 0.110 * dy),
        # shoulder -> outer bulge
        (x + 0.00 * w, y0 + 0.170 * dy),
        (x + 0.30 * w, y0 + 0.220 * dy),
        (x + 0.82 * w, y0 + 0.320 * dy),
        # outer bulge -> center pinch
        (x + 1.00 * w, y0 + 0.390 * dy),
        (x + 0.35 * w, y0 + 0.470 * dy),
        (x + 0.00 * w, mid),
        # center pinch -> lower outer bulge
        (x + 0.35 * w, y0 + 0.530 * dy),
        (x + 1.00 * w, y0 + 0.610 * dy),
        (x + 0.82 * w, y0 + 0.680 * dy),
        # lower bulge -> bottom shoulder
        (x + 0.30 * w, y0 + 0.780 * dy),
        (x + 0.00 * w, y0 + 0.830 * dy),
        (x + 0.00 * w, y0 + 0.890 * dy),
        # bottom shoulder -> bottom inner tip
        (x + 0.00 * w, y0 + 0.940 * dy - 0.2),
        (x + 0.02 * w, y0 + 0.985 * dy - 0.2),
        (x + 0.6 * w, y1 - 0.15),
    ]

    codes = [Path.MOVETO] + [Path.CURVE4] * (len(verts) - 1)

    patch = PathPatch(
        Path(verts, codes),
        facecolor="none",
        edgecolor=color,
        lw=lw,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _accent_text(
    ax,
    x: float,
    y: float,
    prefix: str,
    accent: str,
    suffix: str = "",
    *,
    fontsize: float = 14,
    ha: str = "left",
    va: str = "center",
    weight: str = "bold",
    accent_color: str | None = None,
    base_color: str | None = None,
    zorder: int = 5,
):
    accent_color = accent_color or COLORS["accent"]
    base_color = base_color or COLORS["text"]

    if ha != "left":
        full = prefix + accent + suffix
        ax.text(
            x,
            y,
            full,
            fontsize=fontsize,
            ha=ha,
            va=va,
            color=base_color,
            fontweight=weight,
            zorder=zorder,
        )
        return

    ax.text(
        x,
        y,
        prefix,
        fontsize=fontsize,
        ha="left",
        va=va,
        color=base_color,
        fontweight=weight,
        zorder=zorder,
    )
    dx1 = 0.115 * fontsize * len(prefix) / 10.0
    ax.text(
        x + dx1,
        y,
        accent,
        fontsize=fontsize,
        ha="left",
        va=va,
        color=accent_color,
        fontweight=weight,
        zorder=zorder,
    )
    dx2 = 0.115 * fontsize * len(accent) / 10.0
    if suffix:
        ax.text(
            x + dx1 + dx2,
            y,
            suffix,
            fontsize=fontsize,
            ha="left",
            va=va,
            color=base_color,
            fontweight=weight,
            zorder=zorder,
        )


# -----------------------------------------------------------------------------
# Layer stack builders
# -----------------------------------------------------------------------------


def _sub_block(
    attn_type: str,
    ffn_type: str,
    norm_type: str,
    norm_pos: str,
    *,
    attn_label: str | None = None,
    ffn_label: str | None = None,
    attn_sublabel: str | None = None,
    ffn_sublabel: str | None = None,
) -> list[dict[str, Any]]:
    nl = norm_type.upper()
    al = attn_label or _name(attn_type)
    fl = ffn_label or _name(ffn_type)

    if norm_pos == "pre":
        return [
            {"type": norm_type, "label": nl},
            {"type": attn_type, "label": al, "sublabel": attn_sublabel},
            {"type": "add"},
            {"type": norm_type, "label": nl},
            {"type": ffn_type, "label": fl, "sublabel": ffn_sublabel},
            {"type": "add"},
        ]

    return [
        {"type": attn_type, "label": al, "sublabel": attn_sublabel},
        {"type": "add"},
        {"type": norm_type, "label": nl},
        {"type": ffn_type, "label": fl, "sublabel": ffn_sublabel},
        {"type": "add"},
        {"type": norm_type, "label": nl},
    ]
