#!/usr/bin/env python3
"""Consolidate the leakage-safe reviewer experiments into audit tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test,
    forecast_metrics,
    ramp_metrics,
    skill_score,
)

SEEDS = (11, 23, 37, 53, 71)
HORIZONS = (5, 10, 15)
SOURCES = ("hydro", "solar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_experiments_causal_v4_refit"),
    )
    parser.add_argument(
        "--hydro-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_dtarts_confirmatory_hydro"),
    )
    parser.add_argument(
        "--solar-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_dtarts_confirmatory_solar"),
    )
    parser.add_argument(
        "--extra-dirs",
        nargs="*",
        type=Path,
        default=[
            Path("estudo_rebeca/reviewer_dtarts_confirmatory_hydro_r1"),
            Path("estudo_rebeca/reviewer_dtarts_confirmatory_hydro_r3"),
            Path("estudo_rebeca/reviewer_dtarts_confirmatory_solar_r1"),
            Path("estudo_rebeca/reviewer_dtarts_confirmatory_solar_r3"),
        ],
        help="three-seed raw-input DTARTS directories for the additional assets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_analysis"),
    )
    return parser.parse_args()


def require_complete(directory: Path, expected_runs: int) -> pd.DataFrame:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    recorded_runs = manifest.get("n_runs", expected_runs)
    if not manifest.get("completed") or recorded_runs != expected_runs:
        raise RuntimeError(f"incomplete experiment directory: {directory}")
    metrics = pd.read_csv(directory / "metrics.csv")
    if len(metrics) != expected_runs:
        raise RuntimeError(f"expected {expected_runs} metric rows in {directory}")
    return metrics


def confidence_summary(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["source", "asset", "ons_id", "horizon", "condition", "model"]
    rows = []
    for keys, group in frame.groupby(columns, dropna=False):
        n = len(group)
        row = dict(zip(columns, keys, strict=True))
        row["n_runs"] = n
        for metric in ("mae", "rmse", "mse", "mae_skill_vs_persistence"):
            values = group[metric].to_numpy(float)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if n > 1 else 0.0
            half_width = (
                float(stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = mean - half_width
            row[f"{metric}_ci95_high"] = mean + half_width
        rows.append(row)
    return pd.DataFrame(rows).sort_values(columns).reset_index(drop=True)


def panel_prediction_path(
    panel_dir: Path,
    source: str,
    horizon: int,
    condition: str,
    model: str,
    seed: int,
) -> Path:
    seed_label = str(seed) if model in {"mlp", "tcn"} else "det"
    return (
        panel_dir
        / "predictions"
        / f"{source}_r5_h{horizon}_{condition}_{model}_s{seed_label}.npz"
    )


def dtarts_prediction_path(
    root: Path, source: str, horizon: int, condition: str, seed: int
) -> Path:
    return (
        root
        / "runs"
        / f"{source}_r5_h{horizon}_{condition}_s{seed}"
        / "predictions.npz"
    )


def load_prediction_ensemble(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Load aligned forecast files and average predictions, never losses."""

    actual: np.ndarray | None = None
    origins: np.ndarray | None = None
    target_indices: np.ndarray | None = None
    predictions = []
    for path in paths:
        with np.load(path) as payload:
            member_actual = payload["actual"]
            member_origins = payload["origins"]
            member_targets = payload["target_indices"]
            if actual is None:
                actual = member_actual
                origins = member_origins
                target_indices = member_targets
            elif not (
                np.array_equal(actual, member_actual)
                and np.array_equal(origins, member_origins)
                and np.array_equal(target_indices, member_targets)
            ):
                raise ValueError(f"unaligned ensemble member: {path}")
            predictions.append(payload["predicted"])
    if actual is None:
        raise ValueError("an ensemble needs at least one member")
    return actual, np.mean(np.stack(predictions), axis=0)


def ensemble_summary(panel_dir: Path, dtarts_dirs: dict[str, Path]) -> pd.DataFrame:
    """Metrics for the predeclared five-search DTARTS prediction ensemble."""

    rows = []
    for source in SOURCES:
        for horizon in HORIZONS:
            for condition in ("raw", "causal_filter"):
                actual, predicted = load_prediction_ensemble(
                    [
                        dtarts_prediction_path(
                            dtarts_dirs[source], source, horizon, condition, seed
                        )
                        for seed in SEEDS
                    ]
                )
                with np.load(
                    panel_prediction_path(
                        panel_dir,
                        source,
                        horizon,
                        condition,
                        "persistence",
                        SEEDS[0],
                    )
                ) as persistence_payload:
                    persistence_mae = float(
                        np.mean(np.abs(persistence_payload["predicted"] - actual))
                    )
                metrics = forecast_metrics(actual, predicted)
                metrics.update(ramp_metrics(actual, predicted))
                metrics["mae_skill_vs_persistence"] = skill_score(
                    metrics["mae"], persistence_mae
                )
                row = {
                    "source": source,
                    "horizon": horizon,
                    "condition": condition,
                    "model": "dtarts_ensemble",
                    "ensemble_members": len(SEEDS),
                    "n_runs": 1,
                }
                for metric in ("mae", "rmse", "mse", "mae_skill_vs_persistence"):
                    row[f"{metric}_mean"] = metrics[metric]
                    row[f"{metric}_std"] = 0.0
                    row[f"{metric}_ci95_low"] = metrics[metric]
                    row[f"{metric}_ci95_high"] = metrics[metric]
                row.update(
                    {
                        key: metrics[key]
                        for key in (
                            "ramp_threshold",
                            "ramp_count",
                            "ramp_mae",
                            "ramp_direction_accuracy",
                        )
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["source", "horizon", "condition"]
    ).reset_index(drop=True)


def paired_tests(panel_dir: Path, dtarts_dirs: dict[str, Path]) -> pd.DataFrame:
    """Compare both expected single runs and fair five-model ensembles."""

    rows = []
    for source in SOURCES:
        for horizon in HORIZONS:
            for condition in ("raw", "causal_filter"):
                dt_paths = [
                    dtarts_prediction_path(
                        dtarts_dirs[source], source, horizon, condition, seed
                    )
                    for seed in SEEDS
                ]
                dt_losses = np.stack(
                    [np.load(path)["per_origin_mae"] for path in dt_paths]
                )
                actual, dt_ensemble = load_prediction_ensemble(dt_paths)
                dt_ensemble_loss = np.mean(np.abs(dt_ensemble - actual), axis=1)
                for reference in ("ridge", "mlp", "tcn"):
                    ref_paths = [
                        panel_prediction_path(
                            panel_dir,
                            source,
                            horizon,
                            condition,
                            reference,
                            seed,
                        )
                        for seed in SEEDS
                    ]
                    ref_losses = np.stack(
                        [np.load(path)["per_origin_mae"] for path in ref_paths]
                    )
                    reference_actual, reference_ensemble = load_prediction_ensemble(
                        ref_paths
                    )
                    if not np.array_equal(actual, reference_actual):
                        raise ValueError("DTARTS and reference targets are unaligned")
                    comparisons = {
                        "single_seed_average": (
                            dt_losses.mean(axis=0),
                            ref_losses.mean(axis=0),
                        ),
                        "five_model_ensemble": (
                            dt_ensemble_loss,
                            np.mean(
                                np.abs(reference_ensemble - reference_actual), axis=1
                            ),
                        ),
                    }
                    for forecast_mode, (dt_loss, ref_loss) in comparisons.items():
                        test = diebold_mariano_test(
                            dt_loss, ref_loss, horizon=horizon
                        )
                        rows.append(
                            {
                                "source": source,
                                "horizon": horizon,
                                "condition": condition,
                                "forecast_mode": forecast_mode,
                                "reference": reference,
                                "dtarts_mean_origin_mae": float(dt_loss.mean()),
                                "reference_mean_origin_mae": float(ref_loss.mean()),
                                **test,
                            }
                        )
                if condition == "raw":
                    for reference in ("persistence", "seasonal_naive"):
                        ref_loss = np.load(
                            panel_prediction_path(
                                panel_dir,
                                source,
                                horizon,
                                condition,
                                reference,
                                SEEDS[0],
                            )
                        )["per_origin_mae"]
                        for forecast_mode, dt_loss in (
                            ("single_seed_average", dt_losses.mean(axis=0)),
                            ("five_model_ensemble", dt_ensemble_loss),
                        ):
                            test = diebold_mariano_test(
                                dt_loss, ref_loss, horizon=horizon
                            )
                            rows.append(
                                {
                                    "source": source,
                                    "horizon": horizon,
                                    "condition": condition,
                                    "forecast_mode": forecast_mode,
                                    "reference": reference,
                                    "dtarts_mean_origin_mae": float(dt_loss.mean()),
                                    "reference_mean_origin_mae": float(ref_loss.mean()),
                                    **test,
                                }
                            )
    return pd.DataFrame(rows).sort_values(
        ["source", "horizon", "condition", "forecast_mode", "reference"]
    )


def filter_effect(summary: pd.DataFrame) -> pd.DataFrame:
    paired = summary[summary["condition"].isin(["raw", "causal_filter"])].pivot(
        index=["source", "asset", "ons_id", "horizon", "model"],
        columns="condition",
        values="mae_mean",
    )
    paired = paired.dropna().reset_index()
    paired["causal_minus_raw_mae"] = paired["causal_filter"] - paired["raw"]
    paired["causal_minus_raw_percent"] = (
        100.0 * paired["causal_minus_raw_mae"] / paired["raw"]
    )
    return paired.sort_values(["source", "horizon", "model"])


def cost_summary(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["asset_rank"] == 5]
    return (
        frame.groupby(["source", "condition", "model"])["wall_seconds"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .sort_values(["source", "condition", "model"])
    )


def latex_escape(value: object) -> str:
    return (
        str(value)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def metric_text(row: pd.Series, metric: str) -> str:
    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])
    if int(row["n_runs"]) > 1:
        return f"${mean:.1f} \\pm {std:.1f}$"
    return f"{mean:.1f}"


def render_latex(
    *,
    primary: pd.DataFrame,
    multi_asset: pd.DataFrame,
    filter_delta: pd.DataFrame,
    dm_tests: pd.DataFrame,
    costs: pd.DataFrame,
    dtarts_dirs: dict[str, Path],
) -> str:
    lines = [
        r"\subsection{Native-unit accuracy}",
        r"Tables~\ref{tab:primary_hydro_raw} and~\ref{tab:primary_solar_raw} report the raw-input confirmatory results. Values after $\pm$ are sample standard deviations across five independent fits or searches. The predeclared DTARTS ensemble averages the five members' predictions and is reported as one operational forecast.",
    ]
    display = {
        "persistence": "Persistence",
        "seasonal_naive": "Seasonal naive",
        "ridge": "Ridge",
        "mlp": "MLP",
        "tcn": "TCN",
        "dtarts": "DTARTS",
        "dtarts_ensemble": "DTARTS ensemble",
    }
    for source, label in (
        ("hydro", "Hydropower (Jirau)"),
        ("solar", r"Solar (Gilbu\'es II)"),
    ):
        lines.extend(
            [
                r"\begin{table}[!ht]",
                r"\centering",
                rf"\caption{{Raw-target accuracy in MW for {label}.}}",
                rf"\label{{tab:primary_{source}_raw}}",
                r"\footnotesize",
                r"\begin{tabular}{rlrrr}",
                r"\toprule",
                r"$H$ & Model & MAE (MW) & RMSE (MW) & MAE skill \\",
                r"\midrule",
            ]
        )
        subset = primary[primary["source"] == source]
        for horizon in HORIZONS:
            horizon_rows = subset[subset["horizon"] == horizon].set_index("model")
            for model in display:
                if model not in horizon_rows.index:
                    continue
                row = horizon_rows.loc[model]
                lines.append(
                    f"{horizon} & {display[model]} & {metric_text(row, 'mae')} & "
                    f"{metric_text(row, 'rmse')} & "
                    f"{float(row['mae_skill_vs_persistence_mean']):.3f} \\\\"
                )
            lines.append(r"\addlinespace")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    lines.extend(
        [
            r"\subsection{Cross-asset panel and causal-filter effect}",
            r"\begin{table*}[!ht]",
            r"\centering",
            r"\caption{Raw-target MAE (MW) across the six ONS assets. MLP entries use five seeds; DTARTS uses five seeds for rank-5 primary assets and three for the additional assets.}",
            r"\label{tab:multi_asset_raw}",
            r"\footnotesize",
            r"\begin{tabular}{llrrrrr}",
            r"\toprule",
            r"Source & Asset ($H$) & Persistence & Seasonal & Ridge & MLP & DTARTS \\",
            r"\midrule",
        ]
    )
    for keys, group in multi_asset.groupby(["source", "asset", "horizon"], sort=True):
        models = group.set_index("model")
        required = {"persistence", "seasonal_naive", "ridge", "mlp", "dtarts"}
        if not required.issubset(models.index):
            continue
        lines.append(
            f"{latex_escape(keys[0])} & {latex_escape(keys[1])} ({int(keys[2])}) & "
            f"{models.loc['persistence', 'mae_mean']:.1f} & "
            f"{models.loc['seasonal_naive', 'mae_mean']:.1f} & "
            f"{models.loc['ridge', 'mae_mean']:.1f} & "
            f"{models.loc['mlp', 'mae_mean']:.1f} & "
            f"{models.loc['dtarts', 'mae_mean']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    lines.extend(
        [
            r"\begin{table}[!ht]",
            r"\centering",
            r"\caption{Change in primary-asset MAE when causal filtering replaces raw inputs. Positive values favour raw inputs.}",
            r"\label{tab:causal_filter_delta}",
            r"\footnotesize",
            r"\begin{tabular}{llrr}",
            r"\toprule",
            r"Source & Model & Mean $\Delta$MAE (MW) & Range (MW) \\",
            r"\midrule",
        ]
    )
    primary_delta = filter_delta[filter_delta["ons_id"].isin(["ROUHJI", "CJU_PI5FGID"])]
    for (source, model), group in primary_delta.groupby(["source", "model"]):
        values = group["causal_minus_raw_mae"]
        lines.append(
            f"{latex_escape(source)} & {display.get(model, latex_escape(model))} & "
            f"{values.mean():+.2f} & [{values.min():+.2f}, {values.max():+.2f}] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    lines.extend(
        [
            r"\subsection{Paired tests, stability, and cost}",
            r"\begin{table}[!ht]",
            r"\centering",
            r"\caption{Diebold--Mariano tests on per-origin absolute losses from the predeclared five-model ensembles. Positive loss advantage favours DTARTS.}",
            r"\label{tab:dm_tests}",
            r"\footnotesize",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Source & $H$ & Reference & Advantage (MW) & DM & $p$ \\",
            r"\midrule",
        ]
    )
    selected_dm = dm_tests[
        (dm_tests["condition"] == "raw")
        & (dm_tests["forecast_mode"] == "five_model_ensemble")
        & (dm_tests["reference"].isin(["seasonal_naive", "mlp"]))
    ]
    for _, row in selected_dm.iterrows():
        lines.append(
            f"{latex_escape(row['source'])} & {int(row['horizon'])} & "
            f"{display[str(row['reference'])]} & "
            f"{float(row['mean_loss_advantage']):+.2f} & "
            f"{float(row['dm_statistic']):+.2f} & "
            f"{float(row['p_value']):.3g} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    stability = pd.concat(
        [
            pd.read_csv(path / "architecture_stability.csv")
            for path in dtarts_dirs.values()
        ],
        ignore_index=True,
    )
    lines.extend(
        [
            r"\begin{table*}[!ht]",
            r"\centering",
            r"\caption{DTARTS architecture stability across five seeds. Operation counts denote the number of final cells retaining each operation; exact consistency is the largest fraction sharing one complete inspected architecture.}",
            r"\label{tab:architecture_stability}",
            r"\footnotesize",
            r"\begin{tabular}{lllp{7.2cm}}",
            r"\toprule",
            r"Source & $H$ & Input & Stability summary \\",
            r"\midrule",
        ]
    )
    for keys, group in stability.groupby(["source", "horizon", "condition"]):
        operations = group[group["operation"] != "__exact_architecture__"]
        op_text = ", ".join(
            f"{latex_escape(row.operation)} {int(row.selection_count)}/5"
            for row in operations.itertuples()
        )
        exact = group[group["operation"] == "__exact_architecture__"]
        max_exact = float(exact["selection_frequency"].max()) if len(exact) else 0.0
        lines.append(
            f"{latex_escape(keys[0])} & {int(keys[1])} & "
            f"{latex_escape(keys[2])} & {op_text}; exact={max_exact:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    lines.extend(
        [
            r"\begin{table}[!ht]",
            r"\centering",
            r"\caption{Mean end-to-end wall time per primary-asset run on one RTX 4090.}",
            r"\label{tab:runtime}",
            r"\footnotesize",
            r"\begin{tabular}{llrr}",
            r"\toprule",
            r"Source & Input & Model & Seconds \\",
            r"\midrule",
        ]
    )
    selected_costs = costs[costs["model"].isin(["mlp", "tcn", "dtarts"])]
    for _, row in selected_costs.iterrows():
        lines.append(
            f"{latex_escape(row['source'])} & {latex_escape(row['condition'])} & "
            f"{display[str(row['model'])]} & {float(row['mean']):.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel = require_complete(args.panel_dir, 432)
    hydro = require_complete(args.hydro_dir, 30)
    solar = require_complete(args.solar_dir, 30)
    extra = [require_complete(path, 9) for path in args.extra_dirs]
    dtarts = pd.concat([hydro, solar, *extra], ignore_index=True)
    combined = pd.concat([panel, dtarts], ignore_index=True, sort=False)

    summary = confidence_summary(combined)
    summary.to_csv(args.output_dir / "confidence_summary.csv", index=False)
    filter_delta = filter_effect(summary)
    filter_delta.to_csv(args.output_dir / "filter_effect.csv", index=False)
    dm_tests = paired_tests(
        args.panel_dir, {"hydro": args.hydro_dir, "solar": args.solar_dir}
    )
    dm_tests.to_csv(args.output_dir / "paired_dm_tests.csv", index=False)
    ensembles = ensemble_summary(
        args.panel_dir, {"hydro": args.hydro_dir, "solar": args.solar_dir}
    )
    ensembles.to_csv(args.output_dir / "dtarts_ensemble_summary.csv", index=False)
    costs = cost_summary(combined)
    costs.to_csv(args.output_dir / "cost_summary.csv", index=False)

    primary = summary[
        (summary["source"].isin(SOURCES))
        & (summary["ons_id"].isin(["ROUHJI", "CJU_PI5FGID"]))
        & (summary["condition"] == "raw")
    ]
    primary = pd.concat(
        [primary, ensembles[ensembles["condition"] == "raw"]],
        ignore_index=True,
        sort=False,
    )
    primary.to_csv(args.output_dir / "primary_raw_summary.csv", index=False)
    panel_multi_asset = summary[
        (summary["condition"] == "raw")
        & (
            summary["model"].isin(
                ["persistence", "seasonal_naive", "ridge", "mlp", "tcn", "dtarts"]
            )
        )
    ]
    panel_multi_asset.to_csv(args.output_dir / "multi_asset_summary.csv", index=False)
    latex = render_latex(
        primary=primary,
        multi_asset=panel_multi_asset,
        filter_delta=filter_delta,
        dm_tests=dm_tests,
        costs=costs,
        dtarts_dirs={"hydro": args.hydro_dir, "solar": args.solar_dir},
    )
    (args.output_dir / "reviewer_results_generated.tex").write_text(
        latex, encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
