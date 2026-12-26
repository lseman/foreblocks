"""Matplotlib transformer block helpers for architecture diagrams."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from matplotlib.patches import Circle

from .drawing import (
    COLORS,
    _accent_text,
    _arrow,
    _box,
    _color,
    _container,
    _curly_brace,
    _name,
    _plus,
    _residual_skip,
)


class TransformerBlock:
    """
    Hierarchical block renderer:
      outer model container
        -> repeated stack container
          -> inner repeated layer container
            -> module boxes

    Important style rule:
      The colored repeated stack contains only the repeatable transformer body.
      Token embedding / decoder query input at the bottom and
      final norm / output head at the top stay outside the colored stack.
    """

    BOX_W = 2.35
    BOX_H = 0.46
    GAP = 0.30
    V_PAD = 0.52
    IO_H = 0.72
    PLUS_R = 0.13
    RES_X = 0.42

    OUTER_W_PAD = 0.82
    OUTER_TOP_PAD = 0.70
    OUTER_BOTTOM_PAD = 0.60

    STACK_W_PAD = 0.42
    STACK_TOP_PAD = 0.34
    STACK_BOTTOM_PAD = 0.30

    INNER_W_PAD = 0.26
    INNER_TOP_PAD = 0.26
    INNER_BOTTOM_PAD = 0.22

    OUTSIDE_STACK_TYPES = frozenset(
        {"embedding", "tokenizer", "query_input", "memory", "output"}
    )

    def __init__(
        self,
        title: str,
        layers: Sequence[dict[str, Any]],
        *,
        num_repeats: int | None = None,
        input_label: str = "Input",
        bg_color: str | None = None,
        show_input: bool = True,
        show_output: bool = True,
        stack_label: str | None = None,
        show_inner_group: bool = True,
    ):
        self.title = title
        self.layers = list(layers)
        self.num_repeats = num_repeats
        self.input_label = input_label
        self.bg_color = bg_color or COLORS["model_bg"]
        self.show_input = show_input
        self.show_output = show_output
        self.stack_label = stack_label
        self.show_inner_group = show_inner_group

        self._cx = None
        self._y0 = None
        self._y1 = None
        self._lys: list[float] = []
        self._stack_bounds = None
        self._inner_bounds = None

    def block_width(self) -> float:
        return self.BOX_W + self.RES_X + self.OUTER_W_PAD + 0.65

    def modules_height(self) -> float:
        n = len(self.layers)
        return n * self.BOX_H + max(0, n - 1) * self.GAP

    def outer_height(self) -> float:
        return (
            self.modules_height()
            + self.OUTER_TOP_PAD
            + self.OUTER_BOTTOM_PAD
            + (self.IO_H if self.show_input else 0)
            + (self.IO_H if self.show_output else 0)
            + 0.20
        )

    def total_height(self) -> float:
        return self.outer_height()

    def _is_final_norm(self, idx: int) -> bool:
        spec = self.layers[idx]
        t = spec.get("type", "").lower()
        label = str(spec.get("label", ""))
        return t in {"rmsnorm", "layernorm", "norm"} and label.startswith("Final ")

    def _is_outside_stack(self, idx: int) -> bool:
        spec = self.layers[idx]
        t = spec.get("type", "").lower()
        return t in self.OUTSIDE_STACK_TYPES or self._is_final_norm(idx)

    def _repeat_core_indices(self) -> list[int]:
        return [i for i in range(len(self.layers)) if not self._is_outside_stack(i)]

    def draw(self, ax, cx: float, y_bottom: float) -> float:
        self._cx = cx
        step = self.BOX_H + self.GAP

        y = y_bottom
        if self.show_input:
            y_input_anchor = y
            y += self.IO_H
        else:
            y_input_anchor = None

        outer_y0 = y
        y += self.OUTER_BOTTOM_PAD

        lys: list[float] = []
        for _ in self.layers:
            lys.append(y + self.BOX_H / 2)
            y += step
        y -= self.GAP

        y += self.OUTER_TOP_PAD
        outer_y1 = y

        self._y0, self._y1, self._lys = outer_y0, outer_y1, lys

        bw = self.block_width()
        rx = cx + self.BOX_W / 2 + self.RES_X
        outer_h = outer_y1 - outer_y0

        core_indices = self._repeat_core_indices()

        stack_bounds = None
        inner_bounds = None
        if core_indices:
            fi = core_indices[0]
            li = core_indices[-1]

            # # # tighter colored region: only the repeated stack
            stack_y0 = lys[fi] - self.BOX_H / 2 - self.STACK_BOTTOM_PAD
            stack_y1 = lys[li] + self.BOX_H / 2 + self.STACK_TOP_PAD
            stack_cy = 0.5 * (stack_y0 + stack_y1)
            stack_w = self.BOX_W + self.RES_X + self.STACK_W_PAD
            stack_h = stack_y1 - stack_y0
            stack_bounds = (cx, stack_cy, stack_w, stack_h)

            # inner group should sit INSIDE the colored stack, not create a second visible band
            inner_y0 = stack_y0 + 0.2
            inner_y1 = stack_y1 - 0.2
            inner_cy = 0.5 * (inner_y0 + inner_y1)
            inner_h = max(0.1, inner_y1 - inner_y0)
            inner_w = self.BOX_W + self.RES_X - 0.10
            inner_bounds = (cx, inner_cy, inner_w, inner_h)

        self._stack_bounds = stack_bounds
        self._inner_bounds = inner_bounds

        _container(
            ax,
            cx,
            outer_y0 + outer_h / 2,
            bw,
            outer_h,
            fc=self.bg_color,
            ec=COLORS["block_border"],
            lw=1.4,
            zorder=1,
        )

        # if stack_bounds is not None:
        # sx, sy, sw, sh = stack_bounds
        # _container(
        #     ax,
        #     sx,
        #     sy,
        #     sw,
        #     sh,
        #     fc=COLORS["stack_bg"],
        #     ec=COLORS["block_border"],
        #     lw=1.3,
        #     zorder=2,
        # )

        if inner_bounds and self.show_inner_group:
            ix, iy, iw, ih = inner_bounds
            _container(
                ax,
                ix,
                iy,
                iw,
                ih,
                fc=COLORS["inner_group_bg"],
                ec=COLORS["block_border"],
                lw=1.3,
                zorder=2,
            )

        ax.text(
            cx,
            outer_y1 + 0.30,
            self.title,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=COLORS["text"],
            zorder=5,
        )

        if self.show_input and y_input_anchor is not None:
            _arrow(ax, cx, y_input_anchor + 0.03, cx, outer_y0 - 0.03)
            ax.text(
                cx,
                y_input_anchor - 0.10,
                self.input_label,
                ha="center",
                va="top",
                fontsize=8.5,
                color=COLORS["dim_text"],
                zorder=5,
            )

        if self.show_output:
            _arrow(ax, cx, outer_y1 + 0.03, cx, outer_y1 + self.IO_H - 0.10)

        residuals = self._residual_groups()
        drawn_res = set()

        for i, (spec, ly) in enumerate(zip(self.layers, lys)):
            lt = spec.get("type", "generic").lower()
            label = _name(lt, spec.get("label"))
            sub = spec.get("sublabel")
            is_add = lt == "add"

            if is_add:
                _plus(ax, cx, ly, r=self.PLUS_R)
            else:
                text_color = (
                    "white"
                    if lt
                    in {
                        "self_attn",
                        "mha",
                        "sdp",
                        "gated_attn",
                        "probsparse",
                        "cosine",
                        "local",
                    }
                    else COLORS["text"]
                )

                _box(
                    ax,
                    cx,
                    ly,
                    self.BOX_W,
                    self.BOX_H,
                    label,
                    color=_color(lt),
                    sublabel=sub,
                    fontsize=8.9,
                    text_color=text_color,
                    zorder=4,
                )

            if i > 0:
                prev_lt = self.layers[i - 1].get("type", "").lower()
                y_from = lys[i - 1] + (
                    self.PLUS_R if prev_lt == "add" else self.BOX_H / 2
                )
                y_to = ly - (self.PLUS_R if is_add else self.BOX_H / 2)
                _arrow(ax, cx, y_from, cx, y_to, lw=1.3, zorder=3)

            for grp in residuals:
                si, ei = grp
                if i == ei and grp not in drawn_res:
                    drawn_res.add(grp)
                    self._draw_residual(ax, cx, lys, si, ei, rx)

        if self.num_repeats is not None and inner_bounds:
            ix, iy, iw, ih = inner_bounds
            brace_x = ix - iw / 2 - 0.28
            _curly_brace(
                ax,
                brace_x,
                iy - ih / 2,
                iy + ih / 2,
                width=0.22,
                lw=1.8,
                facing="right",
                color=COLORS["text"],
                zorder=5,
            )
            ax.text(
                brace_x - 0.1,
                iy,
                f"{self.num_repeats}×",
                ha="right",
                va="center",
                fontsize=13,
                fontweight="bold",
                color=COLORS["accent"],
                zorder=5,
            )

        return outer_y1 + (self.IO_H if self.show_output else 0.0)

    def _residual_groups(self) -> list[tuple[int, int]]:
        groups: list[tuple[int, int]] = []
        for ei, spec in enumerate(self.layers):
            if spec.get("type", "").lower() != "add":
                continue
            si = ei - 1
            while si > 0:
                t = self.layers[si].get("type", "").lower()
                if t in (
                    "add",
                    "embedding",
                    "tokenizer",
                    "query_input",
                    "memory",
                    "output",
                ):
                    break
                if self._is_final_norm(si):
                    break
                si -= 1
            groups.append((si, ei))
        return groups

    def _draw_residual(
        self,
        ax,
        cx: float,
        lys: Sequence[float],
        si: int,
        ei: int,
        rx: float,
    ):
        src_lt = self.layers[si].get("type", "").lower()
        is_add = src_lt == "add"
        y_tap = lys[si] + (self.PLUS_R if is_add else self.BOX_H / 2)
        y_dst = lys[ei]
        _residual_skip(
            ax,
            x_right=cx + self.BOX_W / 2,
            rx=rx,
            y_start=y_tap,
            y_end=y_dst,
            plus_r=self.PLUS_R,
        )

    def cross_attn_port(self) -> tuple[float, float] | None:
        for i, spec in enumerate(self.layers):
            if spec.get("type", "").lower() == "cross_attn":
                return (self._cx - self.BOX_W / 2, self._lys[i])
        return None

    def encoder_mem_port(self) -> tuple[float, float]:
        bw = self.block_width()
        return (self._cx + bw / 2, (self._y0 + self._y1) / 2)

    def stack_bounds(self) -> tuple[float, float, float, float] | None:
        return self._stack_bounds

    def inner_bounds(self) -> tuple[float, float, float, float] | None:
        return self._inner_bounds


# -----------------------------------------------------------------------------
# Optional FFN zoom panel
# -----------------------------------------------------------------------------


def _draw_ffn_zoom_panel(
    ax,
    x: float,
    y: float,
    *,
    title: str | None = None,
    ffn_type: str = "swiglu",
    hidden_dim_text: str | None = None,
    scale: float = 1.0,
):
    w = 3.1 * scale
    h = 2.35 * scale
    _container(
        ax,
        x,
        y,
        w,
        h,
        fc=COLORS["zoom_bg"],
        ec=COLORS["block_border"],
        lw=1.3,
        dashed=True,
        zorder=2,
    )

    bw = 1.15 * scale
    bh = 0.34 * scale
    left_x = x - 0.55 * scale
    right_x = x + 0.62 * scale
    top_y = y + 0.70 * scale
    mid_y = y + 0.12 * scale
    bot_y = y - 0.48 * scale
    mul_x = x + 0.10 * scale
    mul_y = y + 0.42 * scale

    _box(
        ax,
        left_x,
        bot_y,
        bw,
        bh,
        "Linear layer",
        COLORS["generic"],
        fontsize=8.5 * scale,
    )
    _box(
        ax,
        left_x,
        mid_y,
        bw,
        bh,
        "SiLU activation" if ffn_type in {"swiglu", "geglu"} else "Activation",
        COLORS["generic"],
        fontsize=8.5 * scale,
    )
    _box(
        ax,
        right_x,
        mid_y,
        bw,
        bh,
        "Linear layer",
        COLORS["generic"],
        fontsize=8.5 * scale,
    )
    _box(
        ax,
        left_x,
        top_y,
        bw,
        bh,
        "Linear layer",
        COLORS["generic"],
        fontsize=8.5 * scale,
    )

    c = Circle(
        (mul_x, mul_y),
        0.12 * scale,
        facecolor="#DDDDDD",
        edgecolor=COLORS["block_border"],
        linewidth=1.1,
        zorder=4,
    )
    ax.add_patch(c)
    ax.text(
        mul_x,
        mul_y,
        "×",
        ha="center",
        va="center",
        fontsize=10 * scale,
        color=COLORS["text"],
        zorder=5,
    )

    _arrow(ax, left_x, bot_y + bh / 2, left_x, mid_y - bh / 2, lw=1.3)
    _arrow(ax, left_x, mid_y + bh / 2, left_x, top_y - bh / 2, lw=1.3)
    ax.plot(
        [right_x - bw / 2, mul_x + 0.12 * scale],
        [mid_y, mid_y],
        color=COLORS["arrow"],
        lw=1.3,
        zorder=3,
    )
    ax.plot(
        [mul_x, mul_x],
        [mid_y, mul_y - 0.12 * scale],
        color=COLORS["arrow"],
        lw=1.3,
        zorder=3,
    )
    ax.plot(
        [mul_x, left_x],
        [mul_y + 0.12 * scale, mul_y + 0.12 * scale],
        color=COLORS["arrow"],
        lw=1.3,
        zorder=3,
    )
    _arrow(ax, mul_x, mul_y + 0.12 * scale, left_x, top_y - bh / 2, lw=1.3)

    if title:
        ax.text(
            x,
            y + h / 2 + 0.20,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=COLORS["text"],
            zorder=5,
        )

    if hidden_dim_text:
        ax.plot(
            [x - 0.05 * scale, x - 0.15 * scale],
            [y - h / 2, y - h / 2 - 0.65 * scale],
            color=COLORS["text"],
            lw=1.0,
            linestyle=(0, (2.0, 1.5)),
            zorder=3,
        )
        _accent_text(
            ax,
            x - 0.90 * scale,
            y - h / 2 - 0.88 * scale,
            "Hidden layer\ndimension of ",
            hidden_dim_text,
            "",
            fontsize=12,
            ha="left",
            va="top",
        )

    return (x, y, w, h)


# -----------------------------------------------------------------------------
# Architecture extraction
# -----------------------------------------------------------------------------
