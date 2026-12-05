"""Lead with difficult-period findings and display all fixed uncertainty checks."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / "6ac570d408c34c2766f0409c/figures"


def main():
    metrics = pd.read_csv(HERE / "analysis/metrics.csv", dtype={"lead": str})
    intervals = pd.read_csv(HERE / "analysis/intervals.csv", dtype={"lead": str})
    subset = metrics[(metrics.dataset == "rolling") &
                     (metrics.regime == "high_persistence_error") & (metrics.lead == "all")]
    pivot = subset.pivot(index="fold", columns="arm", values="mse").loc[
        ["fold1", "fold2", "fold3", "pooled"]]
    gain = 100 * (1 - pivot.msconv / pivot.no_msconv)
    ci = intervals[(intervals.dataset == "rolling") & (intervals.comparison == "no_msconv") &
                   (intervals.regime == "high_persistence_error") & (intervals.lead == "all")]
    pivot.assign(reduction_pct=gain).to_csv(FIG / "msconv_difficult_period_means.csv")
    ci.to_csv(FIG / "msconv_difficult_period_intervals.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    ax = axes[0]
    bars = ax.barh(np.arange(4), gain, height=.55,
                   color=["#2468A0"] * 3 + ["#237C67"])
    for bar, value in zip(bars, gain):
        ax.text(value + .65, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=8)
    ax.set_yticks(np.arange(4), ["Fold 1", "Fold 2", "Fold 3", "Pooled"])
    ax.invert_yaxis()
    ax.set_xlim(0, 42)
    ax.set_xlabel("Mean MSE reduction (%)")
    ax.set_title("(a) Difficult-period findings", fontsize=10)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax = axes[1]
    for confidence, color, offset, marker in [(.95, "#2468A0", -.1, "o"),
                                              (.975, "#B95B19", .1, "D")]:
        sub = ci[ci.confidence == confidence].set_index("block").loc[[24, 72, 168]]
        low = sub.reduction_ci_low_pct.to_numpy()
        high = sub.reduction_ci_high_pct.to_numpy()
        point = np.full(3, gain.loc["pooled"])
        ax.errorbar(point, np.arange(3) + offset,
                    xerr=np.vstack([point-low, high-point]), fmt=marker,
                    markersize=4, capsize=3, color=color,
                    label=f"{confidence*100:g}% interval")
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(np.arange(3), ["24 origins", "72 origins", "168 origins"])
    ax.invert_yaxis()
    ax.set_xlabel("Pooled MSE reduction (%)")
    ax.set_title("(b) Block-length sensitivity", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right",
              bbox_to_anchor=(1, -.23), ncol=2)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "msconv_difficult_periods.pdf")
    fig.savefig(HERE / "analysis/msconv_difficult_periods.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
