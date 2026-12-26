"""
transformer_diagram.py
======================

Raschka-style transformer architecture diagrams using matplotlib.

Main stylistic goals
--------------------
- Flat textbook-style design
- Nested rounded containers (model -> repeated stack -> inner modules)
- Thin borders, straight arrows, generous whitespace
- Curly brace for repetition (e.g. 32×)
- Minimal but readable labels
- Optional encoder-decoder cross-attention wiring
- Optional FFN zoom panel

Quick start
-----------
from darts.visualization import (
    make_encoder_layers,
    make_decoder_layers,
    draw_single_block,
    draw_encoder_decoder,
)

layers = make_decoder_layers(
    self_attn_type="mha",
    cross_attn=False,
    ffn_type="swiglu",
    norm_type="rmsnorm",
    norm_pos="pre",
)

fig, ax = draw_single_block(
    layers,
    title="GPT-style Decoder",
    num_repeats=32,
    input_label="Tokenized text",
)
fig.savefig("gpt_style.png", dpi=220, bbox_inches="tight")
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker

from .cell_panels import (
    _draw_darts_cell_panel,
)
from .drawing import (
    COLORS,
    _accent_text,
    _arrow,
    _name,
    _sub_block,
)
from .specs import (
    extract_logged_cell_specs,
    extract_selected_cell_specs,
    extract_selected_transformer_spec,
)
from .transformer_block import TransformerBlock, _draw_ffn_zoom_panel

# -----------------------------------------------------------------------------
# Figure styling
# -----------------------------------------------------------------------------

_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "font.size": 10,
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
}


# -----------------------------------------------------------------------------
# Palette: flat, pastel, textbook-like
# -----------------------------------------------------------------------------


def make_encoder_layers(
    attn_type: str = "mha",
    ffn_type: str = "feedforward",
    norm_type: str = "rmsnorm",
    norm_pos: str = "pre",
    attn_label: str | None = None,
    ffn_label: str | None = None,
    include_embed: bool = True,
    include_output: bool = True,
    embed_type: str = "embedding",
    embed_label: str = "Token embedding layer",
    embed_sublabel: str | None = None,
    output_label: str = "Linear output layer",
    output_sublabel: str | None = None,
) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    if include_embed:
        layers.append(
            {
                "type": embed_type,
                "label": embed_label,
                "sublabel": embed_sublabel,
            }
        )

    layers += _sub_block(
        attn_type,
        ffn_type,
        norm_type,
        norm_pos,
        attn_label=attn_label,
        ffn_label=ffn_label,
    )

    if norm_pos == "pre" and include_output:
        layers.append({"type": norm_type, "label": f"Final {norm_type.upper()}"})

    if include_output:
        layers.append(
            {
                "type": "output",
                "label": output_label,
                "sublabel": output_sublabel,
            }
        )
    return layers


def make_decoder_layers(
    self_attn_type: str = "mha",
    cross_attn: bool = True,
    ffn_type: str = "feedforward",
    norm_type: str = "rmsnorm",
    norm_pos: str = "pre",
    self_attn_label: str | None = None,
    ffn_label: str | None = None,
    include_embed: bool = True,
    include_output: bool = True,
    embed_type: str = "embedding",
    embed_label: str = "Token embedding layer",
    embed_sublabel: str | None = None,
    output_label: str = "Linear output layer",
    output_sublabel: str | None = None,
    cross_attn_type: str = "cross_attn",
    cross_attn_label: str = "Cross-attention",
    cross_attn_sublabel: str | None = None,
) -> list[dict[str, Any]]:
    nt = norm_type
    nl = nt.upper()
    sal = self_attn_label or (_name(self_attn_type) + " (masked)")
    fl = ffn_label or _name(ffn_type)

    layers: list[dict[str, Any]] = []
    if include_embed:
        layers.append(
            {
                "type": embed_type,
                "label": embed_label,
                "sublabel": embed_sublabel,
            }
        )

    layers += _sub_block(
        self_attn_type,
        ffn_type,
        nt,
        norm_pos,
        attn_label=sal,
        ffn_label=fl,
    )

    if cross_attn:
        half = 3
        layers = layers[:-half]
        if norm_pos == "pre":
            layers += [
                {"type": nt, "label": nl},
                {
                    "type": cross_attn_type,
                    "label": cross_attn_label,
                    "sublabel": cross_attn_sublabel,
                },
                {"type": "add"},
                {"type": nt, "label": nl},
                {"type": ffn_type, "label": fl},
                {"type": "add"},
            ]
        else:
            layers += [
                {
                    "type": cross_attn_type,
                    "label": cross_attn_label,
                    "sublabel": cross_attn_sublabel,
                },
                {"type": "add"},
                {"type": nt, "label": nl},
                {"type": ffn_type, "label": fl},
                {"type": "add"},
                {"type": nt, "label": nl},
            ]

    if norm_pos == "pre" and include_output:
        layers.append({"type": norm_type, "label": f"Final {norm_type.upper()}"})

    if include_output:
        layers.append(
            {
                "type": "output",
                "label": output_label,
                "sublabel": output_sublabel,
            }
        )
    return layers


def make_hybrid_layers(
    linear_attn_type: str = "deltanet",
    full_attn_type: str = "gated_attn",
    ffn_type: str = "moe",
    norm_type: str = "rmsnorm",
    norm_pos: str = "pre",
    ratio: int = 3,
    include_embed: bool = True,
    include_output: bool = True,
) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    if include_embed:
        layers.append({"type": "embedding", "label": "Token embedding layer"})
    for _ in range(ratio):
        layers += _sub_block(
            linear_attn_type,
            ffn_type,
            norm_type,
            norm_pos,
            attn_sublabel="linear attention",
        )
    layers += _sub_block(
        full_attn_type,
        ffn_type,
        norm_type,
        norm_pos,
        attn_sublabel="full attention",
    )
    if norm_pos == "pre" and include_output:
        layers.append({"type": norm_type, "label": f"Final {norm_type.upper()}"})
    if include_output:
        layers.append({"type": "output", "label": "Linear output layer"})
    return layers


# -----------------------------------------------------------------------------
# Core block class
# -----------------------------------------------------------------------------


_TOKENIZER_NAMES = {
    "direct": "direct",
    "patch_8": "patch-8",
    "patch_16": "patch-16",
    "patch_32": "patch-32",
    "multi_scale_patch": "multi-scale patch",
    "hierarchical": "hierarchical patch",
    "variate_tokens": "variate tokens",
}

_QUERY_MODE_NAMES = {
    "repeat_last": "repeat-last",
    "zeros": "zero queries",
    "learned_horizon_queries": "learned horizon",
    "shifted_target": "shifted target",
    "future_covariate_queries": "future covariates",
}

_STYLE_NAMES = {
    "autoregressive": "autoregressive",
    "informer": "informer",
}


def _compact_choice(
    value: Any, mapping: dict[str, str] | None = None, default: str = "unknown"
) -> str:
    if value is None:
        return default
    key = str(value)
    if not key:
        return default
    return mapping.get(key, key.replace("_", " ")) if mapping else key.replace("_", " ")


def _summary_title(base: str, pairs: Iterable[tuple[str, str | None]]) -> str:
    parts = [f"{key}={value}" for key, value in pairs if value and value != "unknown"]
    if not parts:
        return base
    return f"{base}\n" + " | ".join(parts)


def _summary_lines(pairs: Iterable[tuple[str, str | None]]) -> list[str]:
    return [f"{key}: {value}" for key, value in pairs if value and value != "unknown"]


def _draw_side_legend(
    ax,
    x: float,
    y: float,
    *,
    heading: str,
    lines: Sequence[str],
    align: str,
):
    if not lines:
        return

    rows = [
        TextArea(
            heading,
            textprops=dict(
                color=COLORS["text"],
                fontsize=11.2,
                fontweight="bold",
            ),
        )
    ]

    for line in lines:
        key, sep, value = line.partition(":")
        if sep:
            row = HPacker(
                children=[
                    TextArea(
                        f"{key}:",
                        textprops=dict(
                            color=COLORS["text"],
                            fontsize=10.2,
                            fontweight="bold",
                        ),
                    ),
                    TextArea(
                        f" {value.strip()}",
                        textprops=dict(
                            color=COLORS["text"],
                            fontsize=10.2,
                        ),
                    ),
                ],
                align="baseline",
                pad=0,
                sep=2,
            )
        else:
            row = TextArea(
                line,
                textprops=dict(
                    color=COLORS["text"],
                    fontsize=10.2,
                ),
            )
        rows.append(row)

    panel = VPacker(children=rows, align="left", pad=0, sep=5)
    box_alignment = (1.0, 0.5) if align == "right" else (0.0, 0.5)
    annotation = AnnotationBbox(
        panel,
        (x, y),
        xycoords="data",
        box_alignment=box_alignment,
        frameon=True,
        bboxprops=dict(
            fc="#FAFAFB",
            ec=COLORS["block_border"],
            boxstyle="round,pad=0.62,rounding_size=0.34",
            lw=1.0,
        ),
        zorder=5,
    )
    ax.add_artist(annotation)


def make_encoder_layers_from_spec(spec: dict[str, Any]):
    tokenizer = _compact_choice(spec.get("tokenizer"), _TOKENIZER_NAMES)
    self_attn = _compact_choice(spec.get("self_attention"))
    position = _compact_choice(spec.get("self_position"))
    ffn = _compact_choice(spec.get("ffn"))
    layers = make_encoder_layers(
        attn_type=str(spec.get("self_attention", "self_attn")),
        ffn_type=str(spec.get("ffn", "ffn")),
        norm_type="rmsnorm",
        norm_pos="pre",
        attn_label=_name(str(spec.get("self_attention", "self_attn"))),
        ffn_label=_name(str(spec.get("ffn", "ffn"))),
        include_embed=True,
        include_output=True,
        embed_type="tokenizer",
        embed_label="Input tokenizer",
        embed_sublabel=tokenizer,
        output_label="Encoder states",
        output_sublabel=None,
    )
    summary_lines = _summary_lines(
        [
            ("tok", tokenizer),
            ("attn", self_attn),
            ("pos", position),
            ("ffn", ffn),
        ],
    )
    return layers, "Encoder", int(spec.get("num_layers") or 1), summary_lines


def make_decoder_layers_from_spec(spec: dict[str, Any], *, encoder_available: bool):
    style = _compact_choice(spec.get("style"), _STYLE_NAMES)
    query_mode = _compact_choice(spec.get("query_mode"), _QUERY_MODE_NAMES)
    self_attn = _compact_choice(spec.get("self_attention"))
    self_pos = _compact_choice(spec.get("self_position"))
    cross_attn = _compact_choice(spec.get("cross_attention"))
    cross_pos = _compact_choice(spec.get("cross_position"))
    ffn = _compact_choice(spec.get("ffn"))
    memory_queries = spec.get("memory_queries")
    memory_display = (
        f"{memory_queries} queries"
        if memory_queries not in (None, "", "unknown")
        else "unknown"
    )
    include_cross = bool(
        encoder_available and str(spec.get("cross_attention", "none")).lower() != "none"
    )

    embed_label = (
        "Parallel decoder input"
        if str(spec.get("style", "")).lower() == "informer"
        else "Decoder queries"
    )

    layers = make_decoder_layers(
        self_attn_type=str(spec.get("self_attention", "self_attn")),
        cross_attn=include_cross,
        ffn_type=str(spec.get("ffn", "ffn")),
        norm_type="rmsnorm",
        norm_pos="pre",
        self_attn_label=_name(str(spec.get("self_attention", "self_attn")))
        + " (masked)",
        ffn_label=_name(str(spec.get("ffn", "ffn"))),
        include_embed=True,
        include_output=True,
        embed_type="query_input",
        embed_label=embed_label,
        embed_sublabel=query_mode,
        output_label="Forecast head",
        output_sublabel=style,
        cross_attn_type="cross_attn",
        cross_attn_label="Cross-attention",
        cross_attn_sublabel=(f"{cross_attn} | {cross_pos}" if include_cross else None),
    )

    summary_lines = _summary_lines(
        [
            ("style", style),
            ("query", query_mode),
            ("self", self_attn),
            ("pos", self_pos),
            ("ffn", ffn),
            ("mem", memory_display if include_cross else None),
            ("cross", cross_attn if include_cross else "none"),
        ],
    )

    cross_label = None
    if include_cross:
        cross_label = "encoder memory\n(K, V)"
        if memory_queries not in (None, "", "unknown"):
            cross_label = f"encoder memory\n(K, V), {memory_queries} queries"

    return (
        layers,
        "Decoder",
        int(spec.get("num_layers") or 1),
        cross_label,
        summary_lines,
    )


@matplotlib.rc_context(_STYLE)
def draw_selected_transformer_architecture(
    model: Any, title: str | None = None, figsize=None
):
    spec = extract_selected_transformer_spec(model)
    arch_mode = spec["arch_mode"]
    encoder_spec = spec.get("encoder")
    decoder_spec = spec.get("decoder")
    overall_title = title or f"Selected Transformer Architecture ({arch_mode})"

    if arch_mode == "encoder_only" and encoder_spec is not None:
        encoder_layers, encoder_title, encoder_repeats, encoder_summary_lines = (
            make_encoder_layers_from_spec(encoder_spec)
        )
        single_title = overall_title
        if encoder_summary_lines:
            single_title += "\n" + "\n".join(encoder_summary_lines)
        return draw_single_block(
            encoder_layers,
            title=single_title,
            num_repeats=encoder_repeats,
            input_label="History / endogenous series",
            bg_color=COLORS["model_bg"],
            figsize=figsize,
        )

    if arch_mode == "decoder_only" and decoder_spec is not None:
        decoder_layers, decoder_title, decoder_repeats, _, decoder_summary_lines = (
            make_decoder_layers_from_spec(
                decoder_spec,
                encoder_available=False,
            )
        )
        single_title = overall_title
        if decoder_summary_lines:
            single_title += "\n" + "\n".join(decoder_summary_lines)
        return draw_single_block(
            decoder_layers,
            title=single_title,
            num_repeats=decoder_repeats,
            input_label="History-conditioned decoder input",
            bg_color=COLORS["model_bg"],
            figsize=figsize,
        )

    if (
        arch_mode == "encoder_decoder"
        and encoder_spec is not None
        and decoder_spec is not None
    ):
        encoder_layers, encoder_title, encoder_repeats, encoder_summary_lines = (
            make_encoder_layers_from_spec(encoder_spec)
        )
        (
            decoder_layers,
            decoder_title,
            decoder_repeats,
            cross_label,
            decoder_summary_lines,
        ) = make_decoder_layers_from_spec(
            decoder_spec,
            encoder_available=True,
        )
        return draw_encoder_decoder(
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            encoder_title=encoder_title,
            decoder_title=decoder_title,
            encoder_repeats=encoder_repeats,
            decoder_repeats=decoder_repeats,
            encoder_input="History / endogenous series",
            decoder_input="Decoder input sequence",
            title=overall_title,
            figsize=figsize,
            cross_label=cross_label,
            encoder_summary_lines=encoder_summary_lines,
            decoder_summary_lines=decoder_summary_lines,
        )

    fig, ax = plt.subplots(figsize=figsize or (8, 3))
    ax.set_facecolor(COLORS["page_bg"])
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"Unsupported or non-transformer architecture: {arch_mode}",
        ha="center",
        va="center",
        fontsize=12,
        color=COLORS["text"],
        transform=ax.transAxes,
    )
    return fig, ax


# -----------------------------------------------------------------------------
# High-level figure builders
# -----------------------------------------------------------------------------


@matplotlib.rc_context(_STYLE)
def draw_single_block(
    layers: Sequence[dict[str, Any]],
    *,
    title: str = "Transformer block",
    num_repeats: int | None = None,
    input_label: str = "Input",
    bg_color: str | None = None,
    figsize=None,
    add_ffn_zoom: bool = False,
    ffn_zoom_type: str = "swiglu",
    ffn_hidden_dim_text: str | None = None,
    stack_label: str | None = None,
):
    block = TransformerBlock(
        title,
        layers,
        num_repeats=num_repeats,
        input_label=input_label,
        bg_color=bg_color or COLORS["model_bg"],
        stack_label=stack_label,
    )

    base_w = block.block_width() + 1.1
    base_h = block.total_height() + 1.5

    extra_w = 4.1 if add_ffn_zoom else 0.0
    bw = base_w + extra_w
    bh = base_h
    figsize = figsize or (max(6.5, bw), max(8.0, bh))

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["page_bg"])
    ax.set_facecolor(COLORS["page_bg"])
    ax.set_xlim(0, bw)
    ax.set_ylim(-0.2, bh)
    ax.axis("off")

    cx = 0.5 * base_w
    block.draw(ax, cx, 0.45)

    if add_ffn_zoom:
        zoom_x = base_w + 1.75
        zoom_y = 0.68 * bh
        _draw_ffn_zoom_panel(
            ax,
            zoom_x,
            zoom_y,
            ffn_type=ffn_zoom_type,
            hidden_dim_text=ffn_hidden_dim_text,
            scale=1.0,
        )

        if block.inner_bounds() is not None:
            ix, iy, iw, ih = block.inner_bounds()
            target_x = cx + 0.55
            target_y = iy + 0.18
            ax.plot(
                [target_x, zoom_x - 1.6],
                [target_y, zoom_y + 0.05],
                color=COLORS["text"],
                lw=1.1,
                linestyle=(0, (2.0, 1.5)),
                zorder=3,
            )

    plt.tight_layout(pad=0.45)
    return fig, ax


@matplotlib.rc_context(_STYLE)
def draw_encoder_decoder(
    *,
    encoder_layers: Sequence[dict[str, Any]],
    decoder_layers: Sequence[dict[str, Any]],
    encoder_title: str = "Encoder",
    decoder_title: str = "Decoder",
    encoder_repeats: int | None = 6,
    decoder_repeats: int | None = 6,
    encoder_input: str = "Source tokens",
    decoder_input: str = "Target tokens (shifted right)",
    title: str = "Transformer architecture",
    figsize=None,
    cross_label: str = "encoder memory\n(K, V)",
    encoder_summary_lines: Sequence[str] | None = None,
    decoder_summary_lines: Sequence[str] | None = None,
):
    enc = TransformerBlock(
        encoder_title,
        encoder_layers,
        num_repeats=encoder_repeats,
        input_label=encoder_input,
        bg_color=COLORS["model_bg"],
    )
    dec = TransformerBlock(
        decoder_title,
        decoder_layers,
        num_repeats=decoder_repeats,
        input_label=decoder_input,
        bg_color=COLORS["model_bg"],
    )

    gap = 2.3
    side_w = 3.15
    bw = max(enc.block_width(), dec.block_width())
    tw = 2 * bw + gap + 2.6 + 2 * side_w
    th = max(enc.total_height(), dec.total_height()) + 1.2
    figsize = figsize or (tw * 1.02, th * 1.02)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["page_bg"])
    ax.set_facecolor(COLORS["page_bg"])
    ax.set_xlim(0, tw)
    ax.set_ylim(-0.2, th)
    ax.axis("off")

    cx_enc = tw / 2 - bw / 2 - gap / 2
    cx_dec = tw / 2 + bw / 2 + gap / 2

    enc.draw(ax, cx_enc, 0.45)
    dec.draw(ax, cx_dec, 0.45)

    enc_summary_x = cx_enc - enc.block_width() / 2 - 0.55
    dec_summary_x = cx_dec + dec.block_width() / 2 + 0.55
    enc_summary_y = (enc._y0 + enc._y1) / 2
    dec_summary_y = (dec._y0 + dec._y1) / 2

    _draw_side_legend(
        ax,
        enc_summary_x,
        enc_summary_y,
        heading=encoder_title,
        lines=encoder_summary_lines or [],
        align="right",
    )

    _draw_side_legend(
        ax,
        dec_summary_x,
        dec_summary_y,
        heading=decoder_title,
        lines=decoder_summary_lines or [],
        align="left",
    )

    ca_port = dec.cross_attn_port()
    if ca_port:
        mem_x = cx_enc + enc.block_width() / 2
        mem_y = (enc._y0 + enc._y1) / 2
        _arrow(
            ax,
            mem_x,
            mem_y,
            ca_port[0] - 0.02,
            ca_port[1],
            lw=1.5,
            color=COLORS["cross_arrow"],
            zorder=4,
        )

        mid_x = (mem_x + ca_port[0]) / 2
        mid_y = (mem_y + ca_port[1]) / 2 - 0.35
        ax.text(
            mid_x,
            mid_y,
            cross_label,
            ha="center",
            va="top",
            fontsize=8.5,
            color=COLORS["text"],
            bbox=dict(
                fc="white",
                ec=COLORS["block_border"],
                boxstyle="round,pad=0.28",
                lw=1.0,
            ),
            zorder=5,
        )

    ax.text(
        tw / 2,
        th - 0.18,
        title,
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=COLORS["text"],
        zorder=6,
    )

    plt.tight_layout(pad=0.45)
    return fig, ax


@matplotlib.rc_context(_STYLE)
def draw_selected_darts_cell_topology(
    model: Any,
    title: str | None = None,
    figsize=None,
    cell_specs_override: list[dict[str, Any]] | None = None,
    log_text: str | None = None,
):
    cell_specs = cell_specs_override
    if cell_specs is None and log_text:
        cell_specs = extract_logged_cell_specs(model, log_text)
    if not cell_specs:
        cell_specs = extract_selected_cell_specs(model)

    fig, ax = plt.subplots(figsize=figsize or (9.5, 3.8))
    fig.patch.set_facecolor(COLORS["page_bg"])
    ax.set_facecolor(COLORS["page_bg"])
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    if not cell_specs:
        ax.text(
            4.75,
            1.9,
            "No DARTS cell topology available for this model.",
            ha="center",
            va="center",
            fontsize=12,
            color=COLORS["text"],
        )
        return fig, ax

    _draw_darts_cell_panel(
        ax,
        x=4.75,
        y=1.9,
        w=8.7,
        h=3.0,
        cell_specs=cell_specs,
        heading=title,
    )

    plt.tight_layout(pad=0.35)
    return fig, ax


# -----------------------------------------------------------------------------
# Raschka-like model summary figure
# -----------------------------------------------------------------------------


@matplotlib.rc_context(_STYLE)
def draw_model_summary(
    *,
    title: str,
    layers: Sequence[dict[str, Any]],
    num_repeats: int,
    input_label: str = "Sample input text",
    tokenizer_label: str = "Tokenized text",
    top_vocab_text: str | None = None,
    embedding_dim_text: str | None = None,
    hidden_dim_text: str | None = None,
    context_len_text: str | None = None,
    ffn_zoom_type: str = "swiglu",
    figsize=None,
):
    block = TransformerBlock(
        title,
        layers,
        num_repeats=num_repeats,
        input_label=tokenizer_label,
        bg_color=COLORS["model_bg"],
    )

    base_w = block.block_width() + 4.8
    base_h = block.total_height() + 2.0
    figsize = figsize or (9.5, 11.0)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["page_bg"])
    ax.set_facecolor(COLORS["page_bg"])
    ax.set_xlim(0, base_w)
    ax.set_ylim(-0.2, base_h)
    ax.axis("off")

    cx = 3.6
    block.draw(ax, cx, 1.25)

    ax.text(
        cx,
        base_h - 0.28,
        title,
        ha="center",
        va="bottom",
        fontsize=28,
        fontweight="bold",
        color=COLORS["accent"],
        zorder=6,
    )

    ax.text(
        cx,
        0.15,
        input_label,
        ha="center",
        va="center",
        fontsize=14,
        color=COLORS["text"],
        zorder=6,
    )
    _arrow(ax, cx, 0.45, cx, 0.82, lw=1.4)

    if top_vocab_text:
        ox = block._cx + 1.25
        oy = block._y1 + 0.95
        ax.plot(
            [block._cx + 0.72, ox - 0.18],
            [block._y1 - 0.05, oy - 0.10],
            color=COLORS["text"],
            lw=1.0,
            linestyle=(0, (2.0, 1.5)),
            zorder=3,
        )
        _accent_text(
            ax,
            ox,
            oy,
            "Vocabulary size of ",
            top_vocab_text,
            "",
            fontsize=15,
            ha="left",
            va="center",
        )

    if embedding_dim_text:
        ex = block._cx + 2.2
        ey = block._y0 + 1.18
        ax.plot(
            [block._cx + 0.62, ex - 0.15],
            [block._y0 + 1.00, ey + 0.05],
            color=COLORS["text"],
            lw=1.0,
            linestyle=(0, (2.0, 1.5)),
            zorder=3,
        )
        _accent_text(
            ax,
            ex,
            ey,
            "Embedding\ndimension of ",
            embedding_dim_text,
            "",
            fontsize=15,
            ha="left",
            va="center",
        )

    if context_len_text:
        lx = block._cx - 3.0
        ly = block._y0 + 2.3
        ax.plot(
            [block._cx - 2.1, lx + 0.80],
            [block._y0 + 3.3, ly + 0.75],
            color=COLORS["text"],
            lw=1.0,
            linestyle=(0, (2.0, 1.5)),
            zorder=3,
        )
        _accent_text(
            ax,
            lx,
            ly,
            "Supported\ncontext length\nof ",
            context_len_text,
            " tokens",
            fontsize=15,
            ha="left",
            va="center",
        )

    zoom_x = block._cx + 4.85
    zoom_y = block._y0 + 5.0
    _draw_ffn_zoom_panel(
        ax,
        zoom_x,
        zoom_y,
        ffn_type=ffn_zoom_type,
        hidden_dim_text=hidden_dim_text,
        scale=1.05,
    )

    if block.inner_bounds() is not None:
        ix, iy, iw, ih = block.inner_bounds()
        target_x = block._cx + 0.55
        target_y = iy + 0.25
        ax.plot(
            [target_x, zoom_x - 1.65],
            [target_y, zoom_y + 0.10],
            color=COLORS["text"],
            lw=1.0,
            linestyle=(0, (2.0, 1.5)),
            zorder=3,
        )

    plt.tight_layout(pad=0.45)
    return fig, ax


# -----------------------------------------------------------------------------
# Demo
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    OUT = "outputs"
    os.makedirs(OUT, exist_ok=True)

    fig, _ = draw_encoder_decoder(
        encoder_layers=make_encoder_layers(
            attn_type="mha",
            ffn_type="feedforward",
            norm_type="layernorm",
            norm_pos="post",
        ),
        decoder_layers=make_decoder_layers(
            self_attn_type="mha",
            cross_attn=True,
            ffn_type="feedforward",
            norm_type="layernorm",
            norm_pos="post",
        ),
        encoder_title="Encoder",
        decoder_title="Decoder",
        encoder_repeats=6,
        decoder_repeats=6,
        encoder_input="Source tokens",
        decoder_input="Target tokens (shifted)",
        title="Classic Transformer",
        figsize=(13.5, 9.0),
    )
    fig.savefig(f"{OUT}/1_transformer_classic_raschka_style.png", bbox_inches="tight")
    print("Saved: 1_transformer_classic_raschka_style.png")

    fig, _ = draw_single_block(
        make_decoder_layers(
            self_attn_type="mha",
            cross_attn=False,
            ffn_type="swiglu",
            norm_type="rmsnorm",
            norm_pos="pre",
            embed_label="Token embedding layer",
            output_label="Linear output layer",
        ),
        title="GPT / LLaMA-style decoder",
        num_repeats=32,
        input_label="Tokenized text",
        bg_color=COLORS["model_bg"],
        add_ffn_zoom=True,
        ffn_zoom_type="swiglu",
        ffn_hidden_dim_text="11,008",
    )
    fig.savefig(f"{OUT}/2_gpt_llama_raschka_style.png", bbox_inches="tight")
    print("Saved: 2_gpt_llama_raschka_style.png")

    fig, _ = draw_single_block(
        make_encoder_layers(
            attn_type="mha",
            ffn_type="feedforward",
            norm_type="layernorm",
            norm_pos="post",
        ),
        title="BERT encoder",
        num_repeats=12,
        input_label="[CLS] token sequence",
        bg_color=COLORS["model_bg"],
    )
    fig.savefig(f"{OUT}/3_bert_encoder_raschka_style.png", bbox_inches="tight")
    print("Saved: 3_bert_encoder_raschka_style.png")

    fig, _ = draw_single_block(
        make_encoder_layers(
            attn_type="mha",
            ffn_type="moe",
            norm_type="rmsnorm",
            norm_pos="pre",
        ),
        title="MoE encoder",
        num_repeats=24,
        input_label="Tokenized text",
        bg_color=COLORS["model_bg"],
    )
    fig.savefig(f"{OUT}/4_moe_encoder_raschka_style.png", bbox_inches="tight")
    print("Saved: 4_moe_encoder_raschka_style.png")

    fig, _ = draw_single_block(
        make_hybrid_layers(
            linear_attn_type="deltanet",
            full_attn_type="gated_attn",
            ffn_type="moe",
            norm_type="rmsnorm",
            norm_pos="pre",
            ratio=3,
        ),
        title="Hybrid DeltaNet / MoE",
        num_repeats=24,
        input_label="Tokenized text",
        bg_color=COLORS["model_bg"],
    )
    fig.savefig(f"{OUT}/5_deltanet_moe_hybrid_raschka_style.png", bbox_inches="tight")
    print("Saved: 5_deltanet_moe_hybrid_raschka_style.png")

    fig, _ = draw_encoder_decoder(
        encoder_layers=make_encoder_layers(
            attn_type="mha",
            ffn_type="feedforward",
            norm_type="rmsnorm",
            norm_pos="pre",
            include_embed=False,
            include_output=False,
        ),
        decoder_layers=make_encoder_layers(
            attn_type="mha",
            ffn_type="feedforward",
            norm_type="layernorm",
            norm_pos="post",
            include_embed=False,
            include_output=False,
        ),
        encoder_title="Pre-norm",
        decoder_title="Post-norm",
        encoder_repeats=None,
        decoder_repeats=None,
        encoder_input="x (residual stream)",
        decoder_input="x (residual stream)",
        title="Pre-norm vs post-norm",
        figsize=(12.0, 7.5),
    )
    fig.savefig(f"{OUT}/6_prenorm_vs_postnorm_raschka_style.png", bbox_inches="tight")
    print("Saved: 6_prenorm_vs_postnorm_raschka_style.png")

    olmo_layers = make_decoder_layers(
        self_attn_type="mha",
        cross_attn=False,
        ffn_type="swiglu",
        norm_type="rmsnorm",
        norm_pos="pre",
        embed_label="Token embedding layer",
        output_label="Linear output layer",
    )
    fig, _ = draw_model_summary(
        title="OLMo 2 7B",
        layers=olmo_layers,
        num_repeats=32,
        input_label="Sample input text",
        tokenizer_label="Tokenized text",
        top_vocab_text="100k",
        embedding_dim_text="4,096",
        hidden_dim_text="11,008",
        context_len_text="4k",
        ffn_zoom_type="swiglu",
        figsize=(11.0, 12.0),
    )
    fig.savefig(f"{OUT}/7_olmo_like_summary_raschka_style.png", bbox_inches="tight")
    print("Saved: 7_olmo_like_summary_raschka_style.png")

    plt.close("all")
    print(f"\nAll diagrams saved to {OUT}/")
