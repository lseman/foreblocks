#!/usr/bin/env python3
"""Build manuscript architecture diagnostics from all 30 archived searches."""

import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from summarize_five_seed_panel import CELLS, SEEDS, prediction_path


PAPER = Path("paper_revisao")
FIGURES = PAPER / "figures"
OPS = ("Identity", "ResidualMLP", "GRN", "TimeConv", "TCN", "Fourier", "Wavelet")
BLUE, TEAL, INK, MUTED = "#3C64A5", "#2A8175", "#202936", "#667382"
LABELS = [f"{'Hydro' if s == 'hydro' else 'Solar'} · {h} h" for s, h in CELLS]


def collect():
    rows, provenance = [], []
    for source, horizon in CELLS:
        for seed in SEEDS:
            path = prediction_path(source, horizon, seed).with_name("result.json")
            payload = json.loads(path.read_text())
            arch = payload["architecture_summary"]
            counts = dict.fromkeys(OPS, 0)
            for cell in arch["cells"]:
                _, content = cell.split(":", 1)
                for token in content.split(","):
                    match = re.fullmatch(r"\s*(\w+):(\d+)\s*", token)
                    if not match or match[1] not in counts:
                        raise ValueError(f"unrecognised retained-operation record: {path}: {token}")
                    counts[match[1]] += int(match[2])
            total = sum(counts.values())
            if total <= 0:
                raise ValueError(f"empty retained architecture: {path}")
            metrics = payload["metrics"]
            assert metrics["source"] == source and metrics["horizon"] == horizon
            assert metrics["seed"] == seed
            finite = metrics["nonfinite_prediction_values"] == 0
            rows.append({"source": source, "horizon": horizon, "seed": seed,
                         "finite_forecasts": finite, "retained_operations": total,
                         "nonidentity_operations": total - counts["Identity"],
                         "hidden_width": int(arch["hidden_dim"]),
                         "cell_count": len(arch["cells"]),
                         "normalisation": arch["normalization"], **counts})
            provenance.append({"path": str(path),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    frame = pd.DataFrame(rows)
    assert len(frame) == 30 and not frame.duplicated(["source", "horizon", "seed"]).any()
    assert frame.normalisation.isin(["revin", "instance_norm", "identity"]).all()
    for _, group in frame.groupby(["source", "horizon"]):
        assert set(group.seed) == set(SEEDS)
    return frame, provenance


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD3DD")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_axisbelow(True)


def heatmap(frame):
    grouped = frame.groupby(["source", "horizon"])[list(OPS)].sum().reindex(CELLS)
    counts = grouped.to_numpy()
    proportions = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.1, 3.8), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("retained", ["#F6F8FA", "#AEC3E2", BLUE])
    im = ax.imshow(proportions, cmap=cmap, vmin=0, vmax=50, aspect="auto")
    ax.set_xticks(range(len(OPS)), OPS, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(6), LABELS, fontsize=8)
    for i in range(6):
        for j in range(len(OPS)):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if proportions[i, j] >= 35 else INK)
    ax.set_xticks(np.arange(-.5, len(OPS)), minor=True)
    ax.set_yticks(np.arange(-.5, 6), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.axhline(2.5, color="white", linewidth=5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.025)
    cb.set_label("Share of retained operations (%)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    fig.savefig(FIGURES / "retained_operation_heatmap.pdf")
    plt.close(fig)
    grouped.to_csv(FIGURES / "retained_operation_counts.csv")


def size_distribution(frame):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), layout="constrained")
    for ax, metric, title, ylabel in zip(axes,
            ("retained_operations", "hidden_width"),
            ("(a) Retained cell operations", "(b) Hidden width"),
            ("Operation instances per run", "Channels")):
        for x, cell in enumerate(CELLS):
            group = frame[(frame.source == cell[0]) & (frame.horizon == cell[1])].set_index("seed").loc[list(SEEDS)]
            values = group[metric].to_numpy()
            color = BLUE if cell[0] == "hydro" else TEAL
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            ax.vlines(x, q1, q3, color=color, linewidth=7, alpha=.2)
            ax.hlines(median, x-.25, x+.25, color=color, linewidth=1.4)
            for offset, (_, row) in zip(np.linspace(-.16, .16, 5), group.iterrows()):
                ax.scatter(x+offset, row[metric], s=26, color=color,
                           marker="o" if row.finite_forecasts else "x", zorder=3)
        style(ax)
        ax.grid(axis="y", color="#E6EAF0", linewidth=.6)
        ax.set_xticks(range(6), [f"{s.title()}\n{h} h" for s, h in CELLS], fontsize=7)
        ax.set_title(title, loc="left", fontsize=10, pad=12)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlim(-.5, 5.5)
        if metric == "hidden_width":
            ax.set_yticks([32, 64])
            ax.set_ylim(24, 72)
        else:
            ax.set_yticks(range(0, int(frame[metric].max())+2))
            ax.set_ylim(0, frame[metric].max()+.8)
    fig.savefig(FIGURES / "architecture_size_distribution.pdf")
    plt.close(fig)


def normalisation(frame):
    names = ["revin", "instance_norm", "identity"]
    labels = ["RevIN", "Instance normalisation", "Identity"]
    colors = [BLUE, TEAL, "#AAB4C2"]
    fig, ax = plt.subplots(figsize=(7.1, 3.3), layout="constrained")
    left = np.zeros(6)
    for name, label, color in zip(names, labels, colors):
        counts = np.array([sum((frame.source == s) & (frame.horizon == h) &
                               (frame.normalisation == name)) for s, h in CELLS])
        ax.barh(range(6), counts, left=left, height=.62, color=color,
                edgecolor="white", linewidth=1, label=label)
        for y, (start, count) in enumerate(zip(left, counts)):
            if count:
                ax.text(start+count/2, y, str(count), ha="center", va="center",
                        color="white" if name != "identity" else INK, fontsize=10)
        left += counts
    assert np.array_equal(left, np.full(6, 5))
    ax.set_yticks(range(6), LABELS)
    ax.invert_yaxis()
    ax.set_xticks(range(6))
    ax.set_xlim(0, 5)
    ax.set_xlabel("Number of searches (five per setting)", fontsize=8)
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=3,
              frameon=False, fontsize=8)
    fig.savefig(FIGURES / "normalisation_selection.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": MUTED, "pdf.fonttype": 42})
    frame, inputs = collect()
    FIGURES.mkdir(exist_ok=True)
    frame.to_csv(FIGURES / "search_architecture_statistics.csv", index=False)
    heatmap(frame)
    size_distribution(frame)
    normalisation(frame)
    provenance = {"role": "descriptive_architecture_statistics",
                  "searches": len(frame), "seeds": list(SEEDS),
                  "includes_numerically_failed_search": True,
                  "operation_source": "architecture_summary.cells; retained operation-instance counts, not candidate pools",
                  "size_measures": ["retained cell-operation instances including Identity", "hidden width"],
                  "not_measured": "final-model parameter counts and FLOPs",
                  "inputs": inputs}
    (FIGURES / "search_architecture_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(frame.groupby(["source", "horizon"]).agg(
        runs=("seed", "count"), min_ops=("retained_operations", "min"),
        max_ops=("retained_operations", "max"),
        min_width=("hidden_width", "min"), max_width=("hidden_width", "max")).to_string())


if __name__ == "__main__":
    main()
