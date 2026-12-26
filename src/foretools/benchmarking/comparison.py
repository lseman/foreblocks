"""Critical difference plots for paired forecast errors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


def _find_cliques(
    avg_ranks: pd.Series,
    nemenyi_pvalues: pd.DataFrame,
    alpha: float,
) -> list[tuple[float, float]]:
    models = avg_ranks.sort_values().index.tolist()
    ranks = avg_ranks.loc[models].values.astype(float)
    K = len(models)

    not_sig = np.ones((K, K), dtype=bool)
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            mi, mj = models[i], models[j]
            not_sig[i, j] = bool(nemenyi_pvalues.loc[mi, mj] > alpha)

    segments: list[tuple[int, int]] = []
    for i in range(K):
        for j in range(i + 1, K):
            ok = True
            for a in range(i, j + 1):
                for b in range(a + 1, j + 1):
                    if not not_sig[a, b]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                segments.append((i, j))

    maximal: list[tuple[int, int]] = []
    for i, j in segments:
        is_subset = False
        for i2, j2 in segments:
            if (i2 <= i and j <= j2) and (i2 < i or j < j2):
                is_subset = True
                break
        if not is_subset:
            maximal.append((i, j))

    out: list[tuple[float, float]] = [
        (float(ranks[i]), float(ranks[j])) for i, j in maximal
    ]
    out.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    return out


def _plot_cd_diagram(
    ranks_df: pd.DataFrame,
    alpha: float = 0.05,
    title: str = "Critical Difference Diagram",
    figsize: tuple[float, float] = (10, 4),
    save_path: str | None = None,
) -> plt.Figure:
    import matplotlib.pyplot as plt
    from scipy.stats import friedmanchisquare, studentized_range

    try:
        import scikit_posthocs as sp
    except ImportError as exc:
        raise ImportError(
            "scikit-posthocs + scipy required. Install: pip install scikit-posthocs scipy"
        ) from exc

    N, K = ranks_df.shape
    model_names = list(ranks_df.columns)

    ranks = ranks_df.rank(axis=1, method="average", ascending=True)
    avg_ranks = ranks.mean(axis=0).sort_values(ascending=True)

    stat, p_value = friedmanchisquare(*[ranks_df[c].values for c in model_names])

    nemenyi = sp.posthoc_nemenyi_friedman(ranks_df.values)
    nemenyi.index = model_names
    nemenyi.columns = model_names

    q_alpha = float(studentized_range.ppf(1 - alpha, K, np.inf)) / np.sqrt(2)
    cd = q_alpha * np.sqrt(K * (K + 1) / (6.0 * N))

    fig, ax = plt.subplots(figsize=figsize)
    lowv, highv = 1.0, float(K)
    ax.set_xlim(lowv - 0.5, highv + 0.5)
    ax.set_ylim(0.0, 1.0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.get_yaxis().set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", direction="out", pad=5)
    ax.set_xticks(range(1, K + 1))
    ax.set_xlabel("Average Rank (lower is better)", fontsize=11)

    axis_y = 0.70
    ax.hlines(axis_y, lowv, highv, color="black", linewidth=1.4)
    for i in range(1, K + 1):
        ax.vlines(i, axis_y - 0.02, axis_y + 0.02, color="black", linewidth=1.2)

    cd_y = 0.86
    cd_start = lowv
    cd_end = min(highv, lowv + cd)
    ax.hlines(cd_y, cd_start, cd_end, color="black", linewidth=2)
    ax.vlines(cd_start, cd_y - 0.02, cd_y + 0.02, color="black", linewidth=2)
    ax.vlines(cd_end, cd_y - 0.02, cd_y + 0.02, color="black", linewidth=2)
    ax.text(
        (cd_start + cd_end) / 2,
        cd_y + 0.04,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

    sorted_models = avg_ranks.index.tolist()
    sorted_vals = avg_ranks.values.astype(float)
    half = (K + 1) // 2
    left_models, left_vals = sorted_models[:half], sorted_vals[:half]
    right_models, right_vals = sorted_models[half:], sorted_vals[half:]

    text_y_left = np.linspace(0.56, 0.12, len(left_models)) if left_models else []
    text_y_right = np.linspace(0.56, 0.12, len(right_models)) if right_models else []

    for y, m, r in zip(text_y_left, left_models, left_vals):
        ax.plot([r, r], [axis_y, y], "k-", linewidth=0.8)
        ax.plot([r, lowv - 0.30], [y, y], "k-", linewidth=0.8)
        ax.text(lowv - 0.35, y, f"{m} ({r:.2f})", ha="right", va="center", fontsize=9)
        ax.plot(r, axis_y, "ko", markersize=5)

    for y, m, r in zip(text_y_right, right_models, right_vals):
        ax.plot([r, r], [axis_y, y], "k-", linewidth=0.8)
        ax.plot([r, highv + 0.30], [y, y], "k-", linewidth=0.8)
        ax.text(highv + 0.35, y, f"({r:.2f}) {m}", ha="left", va="center", fontsize=9)
        ax.plot(r, axis_y, "ko", markersize=5)

    clique_y = axis_y - 0.09
    cliques = _find_cliques(avg_ranks, nemenyi, alpha)
    for start_r, end_r in cliques:
        ax.hlines(clique_y, start_r, end_r, color="red", linewidth=3, alpha=0.7)
        clique_y -= 0.06

    ax.set_title(f"{title}\n(Friedman p={p_value:.4g})", fontsize=12, pad=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
