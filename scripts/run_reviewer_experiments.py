#!/usr/bin/env python3
"""Run leakage-safe reviewer experiments on the ONS generation panel.

The default panel uses generation-rank positions 1, 3, and 5 for each source.
This objective rule includes the manuscript assets (Jirau and Gilbues II) while
avoiding post-hoc asset selection. Filters are selected on the training period
only and reapplied independently to each historical input window. All targets
and reported errors remain on the raw MW scale.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import scipy
import sklearn
import torch
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from foreblocks.core.evaluation.causal_forecasting import (
    PurgedForecastSplits,
    diebold_mariano_test,
    forecast_metrics,
    gaussian_window,
    identity_window,
    make_purged_forecast_splits,
    ramp_metrics,
    skill_score,
    whittaker_window,
)
from foreblocks.processing.auto_filter import tune_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "estudo_rebeca"

SOURCE_CONFIG = {
    "hydro": {
        "path": DATA_ROOT / "restricao_termica_all.parquet",
        "filter_column": "nom_tipousina",
        "filter_value": "HIDROELÉTRICA",
    },
    "solar": {
        "path": DATA_ROOT / "restricao_fotovoltaica_all.parquet",
        "filter_column": None,
        "filter_value": None,
    },
}


@dataclass(frozen=True)
class AssetSeries:
    source: str
    rank: int
    name: str
    ons_id: str
    timestamps: np.ndarray
    values: np.ndarray
    missing_hours: int


@dataclass(frozen=True)
class FilterChoice:
    name: str
    params: dict[str, float | int]
    objective_value: float
    rel_mae: float
    roughness_ratio: float
    band_penalty: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", nargs="+", choices=sorted(SOURCE_CONFIG), default=["hydro", "solar"]
    )
    parser.add_argument("--asset-ranks", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--lookback", type=int, default=50)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53, 71])
    parser.add_argument("--filter-trials", type=int, default=24)
    parser.add_argument(
        "--skip-filter-sensitivity",
        action="store_true",
        help="Skip the tight/wide guardrail sensitivity selections.",
    )
    parser.add_argument("--mlp-max-iter", type=int, default=80)
    parser.add_argument("--tcn-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["persistence", "seasonal_naive", "ridge", "mlp", "tcn"],
        default=["persistence", "seasonal_naive", "ridge", "mlp", "tcn"],
    )
    parser.add_argument(
        "--conditions", nargs="+", choices=["raw", "causal_filter"], default=["raw", "causal_filter"]
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_ROOT / "reviewer_experiments",
    )
    parser.add_argument("--hydro-path", type=Path)
    parser.add_argument("--solar-path", type=Path)
    parser.add_argument(
        "--confirmation-start",
        help=(
            "Calendar boundary for a new-period confirmation. Asset ranking is "
            "restricted to earlier timestamps and the test partition starts at "
            "this timestamp."
        ),
    )
    parser.add_argument(
        "--protocol-evaluation",
        action="store_true",
        help=(
            "Evaluate on a nested outer-validation block within the first 85%% "
            "of observations; exclude the final held-out test block."
        ),
    )
    parser.add_argument("--quick", action="store_true", help="Run a one-asset smoke profile.")
    args = parser.parse_args()
    if any(rank < 1 for rank in args.asset_ranks):
        parser.error("asset ranks must be positive")
    if any(horizon < 1 for horizon in args.horizons):
        parser.error("horizons must be positive")
    if args.lookback < 24:
        parser.error("lookback must be at least 24 for the seasonal-naive baseline")
    if not args.seeds:
        parser.error("at least one seed is required")
    if args.protocol_evaluation and args.confirmation_start is not None:
        parser.error("--protocol-evaluation and --confirmation-start are mutually exclusive")
    if args.quick:
        args.sources = [args.sources[0]]
        args.asset_ranks = [args.asset_ranks[0]]
        args.horizons = [args.horizons[0]]
        args.seeds = [args.seeds[0]]
        args.filter_trials = min(args.filter_trials, 4)
        args.skip_filter_sensitivity = True
        args.mlp_max_iter = min(args.mlp_max_iter, 8)
        args.tcn_epochs = min(args.tcn_epochs, 2)
    return args


def configure_source_paths(*, hydro_path: Path | None, solar_path: Path | None) -> None:
    """Override source files without changing historical experiment defaults."""

    if hydro_path is not None:
        SOURCE_CONFIG["hydro"]["path"] = hydro_path
    if solar_path is not None:
        SOURCE_CONFIG["solar"]["path"] = solar_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _source_scan(source: str) -> pl.LazyFrame:
    config = SOURCE_CONFIG[source]
    frame = pl.scan_parquet(config["path"])
    if config["filter_column"] is not None:
        frame = frame.filter(
            pl.col(config["filter_column"]) == config["filter_value"]
        )
    return frame.select(
        pl.col("din_instante")
        .cast(pl.String)
        .str.to_datetime(strict=True)
        .alias("din_instante"),
        "nom_usina",
        "id_ons",
        "val_geracao",
    )


def ranked_assets(
    source: str,
    ranks: list[int],
    *,
    selection_end: str | None = None,
) -> list[tuple[int, str, str]]:
    maximum_rank = max(ranks)
    frame = _source_scan(source)
    if selection_end is not None:
        boundary = pd.Timestamp(selection_end).to_pydatetime()
        frame = frame.filter(pl.col("din_instante") < pl.lit(boundary))
    rows = (
        frame
        .group_by(["nom_usina", "id_ons"])
        .agg(pl.col("val_geracao").sum().alias("total_generation"))
        .sort(["total_generation", "nom_usina"], descending=[True, False])
        .head(maximum_rank)
        .collect()
    )
    if rows.height < maximum_rank:
        raise ValueError(f"{source} contains only {rows.height} ranked assets")
    selected = []
    for rank in ranks:
        row = rows.row(rank - 1, named=True)
        selected.append((rank, str(row["nom_usina"]), str(row["id_ons"])))
    return selected


def confirmation_split_kwargs(
    timestamps: np.ndarray,
    confirmation_start: str | None,
) -> dict[str, float]:
    """Return fractions whose test partition starts at a calendar boundary."""

    if confirmation_start is None:
        return {}
    boundary = np.datetime64(pd.Timestamp(confirmation_start).to_datetime64())
    development_size = int(np.searchsorted(timestamps, boundary, side="left"))
    if development_size <= 0 or development_size >= len(timestamps):
        raise ValueError(
            f"confirmation boundary {confirmation_start} is outside the asset series"
        )
    # ``validation_target_end`` is an exclusive boundary. Setting it to the
    # first post-cutoff observation lets validation targets end at the final
    # pre-cutoff hour while the first test target starts exactly at the
    # declared confirmation timestamp. Boundary-crossing windows are purged by
    # ``make_purged_forecast_splits``.
    fitting_end = development_size
    validation_end_fraction = np.nextafter(
        fitting_end / len(timestamps), 1.0
    )
    train_end = int(np.floor(development_size * 0.80))
    train_end_fraction = np.nextafter(train_end / len(timestamps), 1.0)
    return {
        "train_fraction": train_end_fraction,
        "validation_fraction": validation_end_fraction - train_end_fraction,
    }


def load_asset_series(source: str, rank: int, name: str, ons_id: str) -> AssetSeries:
    frame = (
        _source_scan(source)
        .filter((pl.col("nom_usina") == name) & (pl.col("id_ons") == ons_id))
        .collect()
        .to_pandas()
    )
    frame["din_instante"] = pd.to_datetime(frame["din_instante"], errors="raise")
    hourly = (
        frame.set_index("din_instante")["val_geracao"]
        .sort_index()
        .resample("1h")
        .sum(min_count=1)
    )
    complete_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h")
    hourly = hourly.reindex(complete_index)
    missing_hours = int(hourly.isna().sum())
    # ONS absence within an otherwise complete asset record is treated as zero
    # generation, matching the original pipeline without future interpolation.
    hourly = hourly.fillna(0.0).astype(float)
    return AssetSeries(
        source=source,
        rank=rank,
        name=name,
        ons_id=ons_id,
        timestamps=hourly.index.to_numpy(),
        values=hourly.to_numpy(dtype=np.float64),
        missing_hours=missing_hours,
    )


def choose_training_filter(
    values: np.ndarray,
    *,
    train_target_end: int,
    n_trials: int,
    seed: int,
    rel_mae_band: tuple[float, float] = (0.02, 0.12),
    roughness_ratio_band: tuple[float, float] = (0.35, 0.92),
    min_derivative_corr: float = 0.90,
) -> FilterChoice:
    training = values[:train_target_end]
    mean = float(training.mean())
    scale = float(training.std())
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("training series has zero or non-finite standard deviation")
    normalized = pd.Series((training - mean) / scale, name="training_only")
    result = tune_filter(
        normalized,
        n_trials=n_trials,
        seed=seed,
        families=("gaussian", "whittaker"),
        rel_mae_band=rel_mae_band,
        roughness_ratio_band=roughness_ratio_band,
        min_derivative_corr=min_derivative_corr,
    )
    return FilterChoice(
        name=result.name,
        params=result.params,
        objective_value=float(result.objective_value),
        rel_mae=float(result.rel_mae),
        roughness_ratio=float(result.roughness_ratio),
        band_penalty=float(result.band_penalty),
    )


def transform_for_filter(choice: FilterChoice):
    if choice.name == "gaussian":
        return gaussian_window(float(choice.params["sigma"]))
    if choice.name == "whittaker":
        return whittaker_window(
            float(choice.params["lam"]), int(choice.params["order"])
        )
    raise ValueError(f"unsupported causal filter: {choice.name}")


def persistence_predictions(inputs: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(inputs[:, -1:], horizon, axis=1)


def seasonal_naive_predictions(inputs: np.ndarray, horizon: int, period: int = 24) -> np.ndarray:
    if inputs.shape[1] < period:
        raise ValueError("input window is shorter than the seasonal period")
    indices = -period + np.arange(horizon)
    return inputs[:, indices]


def _scaled_data(splits: PurgedForecastSplits):
    x_scaler = StandardScaler().fit(splits.train.inputs)
    target_mean = float(splits.train.targets.mean())
    target_scale = float(splits.train.targets.std())
    if target_scale <= 0.0:
        raise ValueError("training targets have zero variance")

    def x(partition):
        return x_scaler.transform(partition.inputs).astype(np.float32)

    def y(partition):
        return ((partition.targets - target_mean) / target_scale).astype(np.float32)

    return x, y, target_mean, target_scale


def fit_ridge(splits: PurgedForecastSplits) -> tuple[np.ndarray, dict[str, Any]]:
    x, y, target_mean, target_scale = _scaled_data(splits)
    candidates = [0.01, 0.1, 1.0, 10.0, 100.0]
    validation_scores = []
    for alpha in candidates:
        model = Ridge(alpha=alpha)
        model.fit(x(splits.train), y(splits.train))
        prediction = model.predict(x(splits.validation)) * target_scale + target_mean
        validation_scores.append(float(np.mean(np.abs(prediction - splits.validation.targets))))
    best_alpha = candidates[int(np.argmin(validation_scores))]
    combined_x = np.concatenate([x(splits.train), x(splits.validation)])
    combined_y = np.concatenate([y(splits.train), y(splits.validation)])
    final_model = Ridge(alpha=best_alpha).fit(combined_x, combined_y)
    prediction = final_model.predict(x(splits.test)) * target_scale + target_mean
    return prediction, {
        "alpha": best_alpha,
        "validation_mae": min(validation_scores),
        "selection_budget": len(candidates),
    }


def fit_mlp(
    splits: PurgedForecastSplits,
    *,
    seed: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    x, y, target_mean, target_scale = _scaled_data(splits)
    model = MLPRegressor(
        hidden_layer_sizes=(64,),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=8,
        batch_size=128,
        random_state=seed,
    )
    model.fit(x(splits.train), y(splits.train))
    selected_iterations = int(model.n_iter_)
    refit_model = MLPRegressor(
        hidden_layer_sizes=(64,),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=selected_iterations,
        early_stopping=False,
        tol=0.0,
        batch_size=128,
        random_state=seed,
    )
    combined_x = np.concatenate([x(splits.train), x(splits.validation)])
    combined_y = np.concatenate([y(splits.train), y(splits.validation)])
    refit_model.fit(combined_x, combined_y)
    prediction = refit_model.predict(x(splits.test)) * target_scale + target_mean
    return prediction, {
        "hidden_layers": [64],
        "learning_rate": 1e-3,
        "selection_iterations": selected_iterations,
        "refit_iterations": int(refit_model.n_iter_),
        "refit_train_validation": True,
        "max_iter": max_iter,
    }


class TinyTCN(nn.Module):
    def __init__(self, horizon: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=3, padding=4, dilation=2)
        self.head = nn.Linear(16, horizon)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        sequence_length = values.shape[1]
        hidden = torch.relu(self.conv1(values.unsqueeze(1))[:, :, :sequence_length])
        hidden = torch.relu(self.conv2(hidden)[:, :, :sequence_length])
        return self.head(hidden[:, :, -1])


def fit_tcn(
    splits: PurgedForecastSplits,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    set_seed(seed)
    x, y, target_mean, target_scale = _scaled_data(splits)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTCN(splits.train.targets.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x(splits.train)), torch.from_numpy(y(splits.train))),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_x = torch.from_numpy(x(splits.validation)).to(device)
    validation_y = torch.from_numpy(y(splits.validation)).to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    epochs_completed = 0
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = float(criterion(model(validation_x), validation_y).item())
        epochs_completed = epoch + 1
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= 5:
            break
    if best_state is None:
        raise RuntimeError("TCN training did not produce a checkpoint")
    refit_seed = seed * 10_000 + 29_999
    set_seed(refit_seed)
    model = TinyTCN(splits.train.targets.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    combined_x = np.concatenate([x(splits.train), x(splits.validation)])
    combined_y = np.concatenate([y(splits.train), y(splits.validation)])
    refit_loader = DataLoader(
        TensorDataset(torch.from_numpy(combined_x), torch.from_numpy(combined_y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(refit_seed),
    )
    for _ in range(best_epoch):
        model.train()
        for batch_x, batch_y in refit_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        normalized = model(torch.from_numpy(x(splits.test)).to(device)).cpu().numpy()
    prediction = normalized * target_scale + target_mean
    return prediction, {
        "channels": 16,
        "kernel_size": 3,
        "dilations": [1, 2],
        "causal_cropping": True,
        "learning_rate": 1e-3,
        "best_validation_mse_normalized": best_loss,
        "selection_best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "refit_epochs": best_epoch,
        "refit_seed": refit_seed,
        "refit_train_validation": True,
        "max_epochs": epochs,
        "device": str(device),
    }


def evaluate_prediction(
    *,
    actual: np.ndarray,
    predicted: np.ndarray,
    persistence: np.ndarray,
    horizon: int,
) -> tuple[dict[str, float], np.ndarray]:
    metrics = forecast_metrics(actual, predicted)
    reference_metrics = forecast_metrics(actual, persistence)
    metrics["mae_skill_vs_persistence"] = skill_score(
        metrics["mae"], reference_metrics["mae"]
    )
    metrics["rmse_skill_vs_persistence"] = skill_score(
        metrics["rmse"], reference_metrics["rmse"]
    )
    metrics.update(ramp_metrics(actual, predicted))
    paired_loss = np.mean(np.abs(predicted - actual), axis=1)
    reference_loss = np.mean(np.abs(persistence - actual), axis=1)
    metrics.update(diebold_mariano_test(paired_loss, reference_loss, horizon=horizon))
    return metrics, paired_loss


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    args = parse_args()
    configure_source_paths(hydro_path=args.hydro_path, solar_path=args.solar_path)
    torch.use_deterministic_algorithms(True)
    output_dir = args.output_dir.resolve()
    predictions_dir = output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()

    manifest = {
        "command": sys.argv,
        "git_revision": git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "polars": pl.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in (vars(args) | {"output_dir": output_dir}).items()
        },
    }
    write_json(output_dir / "manifest.json", manifest)

    metric_rows: list[dict[str, Any]] = []
    filter_rows: list[dict[str, Any]] = []
    asset_rows: list[dict[str, Any]] = []

    for source in args.sources:
        for rank, name, ons_id in ranked_assets(
            source,
            args.asset_ranks,
            selection_end=args.confirmation_start,
        ):
            asset = load_asset_series(source, rank, name, ons_id)
            split_values = asset.values
            split_kwargs: dict[str, float] = {}
            if args.protocol_evaluation:
                development_end = int(np.floor(len(asset.values) * 0.85))
                split_values = asset.values[:development_end]
                split_kwargs = {
                    "train_fraction": 0.55 / 0.85,
                    "validation_fraction": 0.15 / 0.85,
                }
            elif args.confirmation_start is not None:
                split_kwargs = confirmation_split_kwargs(
                    asset.timestamps, args.confirmation_start
                )
            asset_rows.append({
                "source": source,
                "rank": rank,
                "asset": name,
                "ons_id": ons_id,
                "start": str(asset.timestamps[0]),
                "end": str(asset.timestamps[-1]),
                "n_observations": len(asset.values),
                "missing_hours_filled_zero": asset.missing_hours,
                "target_unit": "MW",
            })
            print(f"[{source} rank={rank}] {name} ({ons_id})", flush=True)

            split_probe = make_purged_forecast_splits(
                split_values,
                lookback=args.lookback,
                horizon=args.horizons[0],
                transform=identity_window,
                **split_kwargs,
            )
            filter_scenarios = {
                "default": {
                    "rel_mae_band": (0.02, 0.12),
                    "roughness_ratio_band": (0.35, 0.92),
                    "min_derivative_corr": 0.90,
                }
            }
            if not args.skip_filter_sensitivity:
                filter_scenarios.update({
                    "tight": {
                        "rel_mae_band": (0.04, 0.10),
                        "roughness_ratio_band": (0.45, 0.85),
                        "min_derivative_corr": 0.92,
                    },
                    "wide": {
                        "rel_mae_band": (0.01, 0.16),
                        "roughness_ratio_band": (0.25, 0.97),
                        "min_derivative_corr": 0.85,
                    },
                })
            selected_filters: dict[str, FilterChoice] = {}
            for scenario, guardrails in filter_scenarios.items():
                choice = choose_training_filter(
                    split_values,
                    train_target_end=split_probe.train_target_end,
                    n_trials=args.filter_trials,
                    seed=args.seeds[0],
                    **guardrails,
                )
                selected_filters[scenario] = choice
                filter_rows.append({
                    "source": source,
                    "asset_rank": rank,
                    "asset": name,
                    "ons_id": ons_id,
                    "scenario": scenario,
                    **asdict(choice),
                    **guardrails,
                    "selection_end_index_exclusive": split_probe.train_target_end,
                    "selection_end_time": str(
                        asset.timestamps[split_probe.train_target_end - 1]
                    ),
                })
            filter_choice = selected_filters["default"]

            for horizon in args.horizons:
                raw_splits = make_purged_forecast_splits(
                    split_values,
                    lookback=args.lookback,
                    horizon=horizon,
                    transform=identity_window,
                    **split_kwargs,
                )
                causal_splits = make_purged_forecast_splits(
                    split_values,
                    lookback=args.lookback,
                    horizon=horizon,
                    transform=transform_for_filter(filter_choice),
                    **split_kwargs,
                )
                splits_by_condition = {"raw": raw_splits, "causal_filter": causal_splits}

                for condition in args.conditions:
                    splits = splits_by_condition[condition]
                    raw_test_inputs = raw_splits.test.inputs
                    persistence = persistence_predictions(raw_test_inputs, horizon)
                    seasonal = seasonal_naive_predictions(raw_test_inputs, horizon)

                    for model_name in args.models:
                        model_seeds: list[int | None]
                        if model_name in {"mlp", "tcn"}:
                            model_seeds = list(args.seeds)
                        else:
                            model_seeds = [None]
                        # Naive baselines do not change with input filtering.
                        if condition == "causal_filter" and model_name in {
                            "persistence",
                            "seasonal_naive",
                        }:
                            continue

                        for seed in model_seeds:
                            run_start = time.perf_counter()
                            metadata: dict[str, Any] = {}
                            if seed is not None:
                                set_seed(seed)
                            if model_name == "persistence":
                                prediction = persistence
                                metadata = {"rule": "last observed raw value"}
                            elif model_name == "seasonal_naive":
                                prediction = seasonal
                                metadata = {"period_hours": 24}
                            elif model_name == "ridge":
                                prediction, metadata = fit_ridge(splits)
                            elif model_name == "mlp":
                                prediction, metadata = fit_mlp(
                                    splits, seed=int(seed), max_iter=args.mlp_max_iter
                                )
                            elif model_name == "tcn":
                                prediction, metadata = fit_tcn(
                                    splits,
                                    seed=int(seed),
                                    epochs=args.tcn_epochs,
                                    batch_size=args.batch_size,
                                )
                            else:
                                raise AssertionError(model_name)
                            elapsed = time.perf_counter() - run_start
                            metrics, paired_loss = evaluate_prediction(
                                actual=splits.test.targets,
                                predicted=prediction,
                                persistence=persistence,
                                horizon=horizon,
                            )
                            row = {
                                "source": source,
                                "asset_rank": rank,
                                "asset": name,
                                "ons_id": ons_id,
                                "horizon": horizon,
                                "condition": condition,
                                "model": model_name,
                                "seed": seed,
                                "evaluation_partition": (
                                    "protocol_evaluation"
                                    if args.protocol_evaluation
                                    else "test"
                                ),
                                "n_train_windows": len(splits.train.inputs),
                                "n_validation_windows": len(splits.validation.inputs),
                                "n_test_windows": len(splits.test.inputs),
                                "test_target_start": str(
                                    asset.timestamps[splits.test.target_indices.min()]
                                ),
                                "test_target_end": str(
                                    asset.timestamps[splits.test.target_indices.max()]
                                ),
                                "wall_seconds": elapsed,
                                "target_unit": "MW",
                                **metrics,
                                "model_metadata": json.dumps(metadata, sort_keys=True),
                            }
                            metric_rows.append(row)
                            artifact_stem = (
                                f"{source}_r{rank}_h{horizon}_{condition}_{model_name}_"
                                f"s{seed if seed is not None else 'det'}"
                            )
                            np.savez_compressed(
                                predictions_dir / f"{artifact_stem}.npz",
                                origins=splits.test.origins,
                                target_indices=splits.test.target_indices,
                                actual=splits.test.targets,
                                predicted=prediction,
                                per_origin_mae=paired_loss,
                            )
                            pd.DataFrame(metric_rows).to_csv(
                                output_dir / "metrics.csv", index=False
                            )
                            print(
                                f"  h={horizon:2d} {condition:13s} {model_name:14s} "
                                f"seed={seed!s:>4s} MAE={metrics['mae']:.3f} MW "
                                f"({elapsed:.1f}s)",
                                flush=True,
                            )

    pd.DataFrame(asset_rows).to_csv(output_dir / "dataset_manifest.csv", index=False)
    pd.DataFrame(filter_rows).to_csv(output_dir / "filter_selection.csv", index=False)
    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)
    stochastic = metrics_frame[metrics_frame["seed"].notna()]
    if not stochastic.empty:
        group_columns = [
            "source",
            "asset_rank",
            "asset",
            "ons_id",
            "horizon",
            "condition",
            "model",
        ]
        summary = (
            stochastic.groupby(group_columns, dropna=False)[
                ["mae", "rmse", "mse", "mae_skill_vs_persistence", "wall_seconds"]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary.columns = [
            "_".join(str(part) for part in column if part).rstrip("_")
            if isinstance(column, tuple)
            else str(column)
            for column in summary.columns
        ]
        summary.to_csv(output_dir / "seed_summary.csv", index=False)

    manifest["wall_seconds"] = time.time() - started_at
    manifest["completed"] = True
    write_json(output_dir / "manifest.json", manifest)
    print(f"Completed reviewer experiments in {manifest['wall_seconds']:.1f}s")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
