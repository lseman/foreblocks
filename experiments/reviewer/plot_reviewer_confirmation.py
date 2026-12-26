#!/usr/bin/env python3
"""Create manuscript diagnostics from the reported standalone hydro runs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import gaussian_window, ramp_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("estudo_rebeca/reviewer_focused_hydro_confirmation")
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--h5-seed", type=int, default=11)
    parser.add_argument("--h10-seed", type=int, default=23)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper_revisao/figures")
    )
    return parser.parse_args()


def load_series(path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    frame = pd.read_parquet(path)
    frame = frame.loc[
        (frame["nom_usina"] == "Jirau") & (frame["id_ons"] == "ROUHJI"),
        ["din_instante", "val_geracao"],
    ].copy()
    frame["din_instante"] = pd.to_datetime(frame["din_instante"], errors="raise")
    hourly = (
        frame.set_index("din_instante")["val_geracao"]
        .sort_index()
        .resample("1h")
        .sum(min_count=1)
    )
    index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h")
    hourly = hourly.reindex(index).fillna(0.0).astype(float)
    return index, hourly.to_numpy()


def selected_sigma(path: Path) -> float:
    row = pd.read_csv(path).query("scenario == 'default'").iloc[0]
    if row["name"] != "gaussian":
        raise ValueError("the frozen focused filter is not Gaussian")
    return float(ast.literal_eval(row["params"])["sigma"])


def plot_causal_filter(
    root: Path,
    output_dir: Path,
    timestamps: pd.DatetimeIndex,
    values: np.ndarray,
    sigma: float,
    forecast_path: Path,
) -> None:
    with np.load(forecast_path) as result:
        origin = int(result["origins"][0])
    lookback = 50
    horizon = 10
    history = values[origin - lookback : origin]
    filtered = gaussian_window(sigma)(history)
    future = values[origin : origin + horizon]
    history_time = timestamps[origin - lookback : origin]
    future_time = timestamps[origin : origin + horizon]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(7.2, 4.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )
    ax_top.plot(history_time, history, color="0.35", lw=1.25, label="Raw history")
    ax_top.plot(
        history_time,
        filtered,
        color="#1764ab",
        lw=1.7,
        label=rf"Causal Gaussian input ($\sigma={sigma:.3f}$)",
    )
    ax_top.plot(
        future_time,
        future,
        color="#d1495b",
        lw=1.25,
        ls="--",
        label="Raw future (display only)",
    )
    ax_top.axvline(timestamps[origin], color="black", lw=0.9, ls=":")
    ax_top.set_ylabel("Generation (MW)")
    ax_top.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax_top.grid(alpha=0.2)

    ax_bottom.plot(
        history_time,
        history - filtered,
        color="#7b2cbf",
        lw=1.15,
        label="Raw minus filtered",
    )
    ax_bottom.axhline(0.0, color="0.2", lw=0.7)
    ax_bottom.axvline(timestamps[origin], color="black", lw=0.9, ls=":")
    ax_bottom.set_ylabel("Residual (MW)")
    ax_bottom.set_xlabel("Time")
    ax_bottom.grid(alpha=0.2)
    ax_bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    fig.align_ylabels()
    fig.savefig(output_dir / "causal_filter_example.pdf", bbox_inches="tight")
    plt.close(fig)


def nonoverlapping_blocks(payload: dict[str, np.ndarray], hours: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    horizon = payload["actual"].shape[1]
    rows = np.arange(0, min(payload["actual"].shape[0], hours), horizon)
    return (
        payload["target_indices"][rows].reshape(-1)[:hours],
        payload["actual"][rows].reshape(-1)[:hours],
        payload["predicted"][rows].reshape(-1)[:hours],
    )


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def plot_forecasts(
    root: Path,
    output_dir: Path,
    timestamps: pd.DatetimeIndex,
    forecast_paths: dict[int, Path],
) -> None:
    specifications = [
        (5, "Ridge", "hydro_r1_h5_raw_ridge_sdet.npz"),
        (10, "Seasonal naive", "hydro_r1_h10_raw_seasonal_naive_sdet.npz"),
    ]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 5.3),
        sharex=True,
        gridspec_kw={"hspace": 0.18},
    )
    for ax, (horizon, baseline_name, baseline_file) in zip(axes, specifications):
        proposed = load_npz(forecast_paths[horizon])
        baseline = load_npz(root / "baselines/predictions" / baseline_file)
        indices, actual, forecast = nonoverlapping_blocks(proposed, 168)
        baseline_indices, baseline_actual, baseline_forecast = nonoverlapping_blocks(
            baseline, 168
        )
        if not np.array_equal(indices, baseline_indices) or not np.array_equal(
            actual, baseline_actual
        ):
            raise ValueError(f"unaligned proposed and baseline forecasts at H={horizon}")
        time = timestamps[indices]
        ax.plot(time, actual, color="black", lw=1.25, label="Observed")
        ax.plot(time, forecast, color="#1764ab", lw=1.15, label="Standalone DTARTS")
        ax.plot(
            time,
            baseline_forecast,
            color="#d1495b",
            lw=1.0,
            alpha=0.9,
            label=baseline_name,
        )
        ax.set_ylabel("Generation (MW)")
        ax.set_title(rf"Hydropower, $H={horizon}$ h", loc="left", fontsize=10)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("Time")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.align_ylabels()
    fig.savefig(
        output_dir / "focused_hydro_forecast_comparison.pdf", bbox_inches="tight"
    )
    plt.close(fig)


def write_ramp_table(root, output_dir, forecast_paths, values):
    rows = []
    for horizon, baseline, model in ((5, "Ridge", "ridge"),
                                      (10, "Seasonal naive", "seasonal_naive")):
        proposed = load_npz(forecast_paths[horizon])
        reference = load_npz(root / "baselines/predictions" /
                             f"hydro_r1_h{horizon}_raw_{model}_sdet.npz")
        for field in ("origins", "target_indices", "actual"):
            if not np.array_equal(proposed[field], reference[field]):
                raise ValueError(f"unaligned ramp diagnostic at H={horizon}: {field}")
        np.testing.assert_allclose(proposed["actual"], values[proposed["target_indices"]])
        saved = json.loads(forecast_paths[horizon].with_name("result.json").read_text())
        for name, payload in (("DTARTS", proposed), (baseline, reference)):
            metrics = ramp_metrics(payload["actual"], payload["predicted"])
            if name == "DTARTS":
                for key, value in metrics.items():
                    if not np.isclose(value, saved["metrics"][key]):
                        raise ValueError(f"ramp metric differs from archived run: {key}")
            rows.append({"horizon": horizon, "forecast": name, **metrics})
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "standalone_hydro_ramp_metrics.csv", index=False)
    thresholds = frame.ramp_threshold.to_numpy()
    np.testing.assert_allclose(thresholds, thresholds[0])
    lines = [r"% Generated by experiments/reviewer/plot_reviewer_confirmation.py.",
             r"\begin{table}[!ht]", r"\centering",
             r"\caption{\rev{Large-ramp diagnostic for the standalone hydropower",
             r"runs reported in Tables~\ref{tab:new_period_confirmation} and",
             r"\ref{tab:new_period_anchor_tests}. Ramps are raw within-horizon",
             f"changes at or above the 90th-percentile magnitude ({thresholds[0]:.3f} MW).",
             r"Lower ramp MAE and higher direction accuracy are better.}}",
             r"\label{tab:focused_hydro_ramps}", r"\begingroup", r"\color{blue}",
             r"\footnotesize", r"\begin{tabular}{llrrr}", r"\toprule",
             r"$H$ & Forecast & Ramps & Ramp MAE (MW) & Direction (\%) \\",
             r"\midrule"]
    for row in rows:
        group = frame[frame.horizon == row["horizon"]]
        mae = f"{row['ramp_mae']:.3f}"
        direction = f"{100 * row['ramp_direction_accuracy']:.2f}"
        if np.isclose(row["ramp_mae"], group.ramp_mae.min()):
            mae = r"\textbf{" + mae + "}"
        if np.isclose(row["ramp_direction_accuracy"], group.ramp_direction_accuracy.max()):
            direction = r"\textbf{" + direction + "}"
        lines.append(f"{row['horizon']} & {row['forecast']} & {int(row['ramp_count'])} & "
                     + mae + " & " + direction + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}"])
    (output_dir.parent / "standalone_hydro_ramps_generated.tex").write_text("\n".join(lines)+"\n")
    print(frame.to_string(index=False))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamps, values = load_series(args.root / "data/hydro_jirau.parquet")
    sigma = selected_sigma(args.root / "baselines/filter_selection.csv")
    seeds = {5: args.h5_seed, 10: args.h10_seed}
    forecast_paths = {h: args.root / "dtarts/runs" /
                      f"hydro_r1_h{h}_raw_s{seed}/predictions.npz"
                      for h, seed in seeds.items()}
    write_ramp_table(args.root, args.output_dir, forecast_paths, values)
    plot_causal_filter(args.root, args.output_dir, timestamps, values, sigma, forecast_paths[10])
    plot_forecasts(args.root, args.output_dir, timestamps, forecast_paths)
    provenance = {
        "forecast_role": "standalone DTARTS representatives matching the current accuracy tables",
        "run_selection": "lowest observed external MAE among five searches; retrospective",
        "selected_seeds": seeds,
        "example_selection": "first external origin / first 168 external hours; no example-window selection by error",
        "ramp_definition": "all per-origin within-horizon differences above the raw observed 90th percentile",
        "series": str(args.root / "data/hydro_jirau.parquet"),
        "filter_selection": str(args.root / "baselines/filter_selection.csv"),
        "gaussian_sigma": sigma,
        "forecast_artifacts": [str(path) for path in forecast_paths.values()],
        "artifact_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in forecast_paths.values()},
    }
    (args.output_dir / "reviewer_plot_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
