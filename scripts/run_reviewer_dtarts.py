#!/usr/bin/env python3
"""Run leakage-safe multi-seed DTARTS reviewer experiments.

This script reuses the asset, split, filter, and metric definitions from
``run_reviewer_experiments.py``. Each completed run is checkpointed as an
independent directory, so interrupted matrices can resume without repeating
finished architecture searches.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from run_reviewer_experiments import (
    DATA_ROOT,
    FilterChoice,
    configure_source_paths,
    confirmation_split_kwargs,
    evaluate_prediction,
    git_revision,
    load_asset_series,
    persistence_predictions,
    ranked_assets,
    set_seed,
    transform_for_filter,
)
from torch.utils.data import DataLoader, TensorDataset

from darts import DARTSTrainer
from darts.architecture.common.inspector import ArchitectureInspector
from foreblocks.core.evaluation.causal_forecasting import (
    identity_window,
    make_purged_forecast_splits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=["hydro", "solar"], default=["hydro", "solar"])
    parser.add_argument("--asset-rank", type=int, default=5)
    parser.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--conditions", nargs="+", choices=["raw", "causal_filter"], default=["raw", "causal_filter"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53, 71])
    parser.add_argument("--lookback", type=int, default=50)
    parser.add_argument("--num-candidates", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--search-epochs", type=int, default=32)
    parser.add_argument(
        "--phase3-rung-epochs",
        nargs="+",
        type=int,
        default=[2, 4, 8],
        help="Cumulative ASHA budgets; use only the search budget to fully train all finalists.",
    )
    parser.add_argument("--final-epochs", type=int, default=50)
    parser.add_argument(
        "--final-restarts",
        type=int,
        default=3,
        help="Predeclared scratch initializations selected by validation loss.",
    )
    parser.add_argument(
        "--include-warm-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include searched weights as a validation-selected final-training finalist.",
    )
    parser.add_argument(
        "--warm-start-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fine-tune searched weights without additional scratch finalists.",
    )
    parser.add_argument("--phase1-workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--residual-anchor",
        choices=["none", "persistence", "seasonal_naive"],
        default="none",
        help="Train DTARTS to predict a correction to a deterministic anchor.",
    )
    parser.add_argument(
        "--residual-weight",
        type=float,
        default=1.0,
        help="Predeclared shrinkage applied to the learned residual correction.",
    )
    parser.add_argument(
        "--nonfinite-policy",
        choices=["error", "archive"],
        default="error",
        help=(
            "Fail on non-finite forecasts, or archive them for a separately "
            "predeclared downstream safety fallback."
        ),
    )
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=DATA_ROOT / "reviewer_experiments_causal_v4_refit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_ROOT / "reviewer_dtarts_stable_gpu",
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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Evaluate on validation; never supply or score the held-out loader.",
    )
    parser.add_argument(
        "--protocol-evaluation",
        action="store_true",
        help=(
            "Choose the search protocol on a nested chronological split of the "
            "first 85%% of observations; the original held-out test is excluded."
        ),
    )
    parser.add_argument(
        "--refit-train-validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After validation selects the architecture and epoch count, refit "
            "the frozen architecture on train plus validation before evaluation."
        ),
    )
    args = parser.parse_args()
    if args.final_restarts < 1:
        parser.error("--final-restarts must be at least 1")
    if any(epoch < 1 or epoch > args.search_epochs for epoch in args.phase3_rung_epochs):
        parser.error("phase-3 rung epochs must lie between 1 and --search-epochs")
    if args.warm_start_only and not args.include_warm_start:
        parser.error("--warm-start-only requires --include-warm-start")
    if args.validation_only and args.protocol_evaluation:
        parser.error("choose at most one protocol-evaluation mode")
    if not 0.0 <= args.residual_weight <= 1.0:
        parser.error("--residual-weight must lie in [0, 1]")
    if args.residual_anchor == "none" and args.residual_weight != 1.0:
        parser.error("--residual-weight requires a residual anchor")
    if args.protocol_evaluation and args.confirmation_start is not None:
        parser.error("--protocol-evaluation and --confirmation-start are mutually exclusive")
    if args.smoke:
        args.sources = [args.sources[0]]
        args.horizons = [args.horizons[0]]
        args.conditions = [args.conditions[0]]
        args.seeds = [args.seeds[0]]
        args.num_candidates = 2
        args.top_k = 1
        args.search_epochs = 2
        args.phase3_rung_epochs = [2]
        args.final_epochs = 2
        args.final_restarts = 1
    return args


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return repr(value)


def extract_discrete_operations(architecture: Any) -> list[str]:
    """Collect retained operation names from a serialized architecture."""

    aliases = {
        "IdentityOp": "Identity",
        "ResidualMLPOp": "ResidualMLP",
        "TimeConvOp": "TimeConv",
        "TCNOp": "TCN",
        "FourierOp": "Fourier",
        "GRNOp": "GRN",
        "WaveletOp": "Wavelet",
    }
    known = set(aliases.values())
    found: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            for token in value.replace("(", " ").replace(")", " ").replace(":", " ").split():
                normalized = aliases.get(token, token)
                if normalized in known:
                    found.append(normalized)

    visit(architecture)
    return sorted(set(found))


def load_filter_choice(panel_dir: Path, source: str, asset_rank: int) -> FilterChoice:
    selections = pd.read_csv(panel_dir / "filter_selection.csv")
    row = selections[
        (selections["source"] == source)
        & (selections["asset_rank"] == asset_rank)
        & (selections["scenario"] == "default")
    ]
    if len(row) != 1:
        raise ValueError(
            f"expected one default filter for {source} rank {asset_rank}, got {len(row)}"
        )
    item = row.iloc[0]
    params = ast.literal_eval(str(item["params"]))
    return FilterChoice(
        name=str(item["name"]),
        params=params,
        objective_value=float(item["objective_value"]),
        rel_mae=float(item["rel_mae"]),
        roughness_ratio=float(item["roughness_ratio"]),
        band_penalty=float(item["band_penalty"]),
    )


def make_loaders(splits, seed: int, batch_size: int = 64):
    train_values = np.concatenate(
        [splits.train.inputs.reshape(-1), splits.train.targets.reshape(-1)]
    )
    mean = float(train_values.mean())
    scale = float(train_values.std())
    if scale <= 0.0:
        raise ValueError("training data has zero variance")

    def tensors(partition):
        inputs = ((partition.inputs - mean) / scale).astype(np.float32)[..., None]
        targets = ((partition.targets - mean) / scale).astype(np.float32)[..., None]
        return torch.from_numpy(inputs), torch.from_numpy(targets)

    train_x, train_y = tensors(splits.train)
    validation_x, validation_y = tensors(splits.validation)
    test_x, test_y = tensors(splits.test)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(
            TensorDataset(train_x, train_y),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        ),
        DataLoader(
            TensorDataset(validation_x, validation_y),
            batch_size=batch_size,
            shuffle=False,
        ),
        DataLoader(
            TensorDataset(test_x, test_y),
            batch_size=batch_size,
            shuffle=False,
        ),
        mean,
        scale,
    )


def make_residual_loaders(splits, seed: int, batch_size: int = 64):
    """Scale historical inputs and residual targets independently."""

    input_mean = float(splits.train.inputs.mean())
    input_scale = float(splits.train.inputs.std())
    target_mean = float(splits.train.targets.mean())
    target_scale = float(splits.train.targets.std())
    if input_scale <= 0.0 or target_scale <= 0.0:
        raise ValueError("residual training data has zero variance")

    def tensors(partition):
        inputs = ((partition.inputs - input_mean) / input_scale).astype(np.float32)[..., None]
        targets = ((partition.targets - target_mean) / target_scale).astype(np.float32)[..., None]
        return torch.from_numpy(inputs), torch.from_numpy(targets)

    train_x, train_y = tensors(splits.train)
    validation_x, validation_y = tensors(splits.validation)
    test_x, test_y = tensors(splits.test)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(TensorDataset(validation_x, validation_y), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size, shuffle=False),
        input_mean,
        input_scale,
        target_mean,
        target_scale,
    )


def anchor_predictions(inputs: np.ndarray, horizon: int, name: str) -> np.ndarray:
    if name == "persistence":
        return persistence_predictions(inputs, horizon)
    if name == "seasonal_naive":
        indices = -24 + np.arange(horizon)
        return inputs[:, indices]
    raise ValueError(f"unsupported residual anchor: {name}")


def residualize_splits(splits, raw_splits, *, horizon: int, anchor: str):
    def residual_partition(partition, raw_partition):
        return replace(
            partition,
            targets=raw_partition.targets
            - anchor_predictions(raw_partition.inputs, horizon, anchor),
        )

    return replace(
        splits,
        train=residual_partition(splits.train, raw_splits.train),
        validation=residual_partition(splits.validation, raw_splits.validation),
        test=residual_partition(splits.test, raw_splits.test),
    )


def make_combined_refit_loaders(
    splits,
    *,
    mean: float,
    scale: float,
    target_mean: float | None = None,
    target_scale: float | None = None,
    seed: int,
    batch_size: int = 64,
):
    """Build deterministic train+validation loaders under training scaling."""

    inputs = np.concatenate([splits.train.inputs, splits.validation.inputs])
    targets = np.concatenate([splits.train.targets, splits.validation.targets])
    target_mean = mean if target_mean is None else target_mean
    target_scale = scale if target_scale is None else target_scale
    inputs = ((inputs - mean) / scale).astype(np.float32)[..., None]
    targets = ((targets - target_mean) / target_scale).astype(np.float32)[..., None]
    dataset = TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    evaluation_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return train_loader, evaluation_loader


def predict(model, loader, device: str, mean: float, scale: float) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for inputs, _ in loader:
            prediction = model(inputs.to(device))
            if isinstance(prediction, (tuple, list)):
                prediction = prediction[0]
            array = prediction.detach().cpu().numpy()
            if array.ndim == 3 and array.shape[-1] == 1:
                array = array[..., 0]
            outputs.append(array)
    return np.concatenate(outputs, axis=0) * scale + mean


def run_one(
    *,
    source: str,
    asset_rank: int,
    horizon: int,
    condition: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    final_seed_count = 1 if args.warm_start_only else args.final_restarts
    run_id = f"{source}_r{asset_rank}_h{horizon}_{condition}_s{seed}"
    run_dir = args.output_dir / "runs" / run_id
    result_path = run_dir / "result.json"
    if result_path.is_file():
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        search_config = payload.get("search_config", {})
        if (
            payload.get("completed")
            and "architecture_summary" in payload
            and search_config.get("max_workers") == args.phase1_workers
            and len(search_config.get("final_restart_seeds", []))
            == final_seed_count
            and search_config.get("final_include_warm_start")
            == args.include_warm_start
            and search_config.get("retrain_final_from_scratch")
            == (not args.warm_start_only)
            and search_config.get("phase3_rung_epochs")
            == sorted({*args.phase3_rung_epochs, args.search_epochs})
            and payload.get("final_refit", {}).get("enabled")
            == (args.refit_train_validation and not args.validation_only)
            and payload.get("metrics", {}).get("evaluation_partition")
            == (
                "protocol_evaluation"
                if args.protocol_evaluation
                else "validation"
                if args.validation_only
                else "test"
            )
            and search_config.get("residual_anchor", "none")
            == args.residual_anchor
            and search_config.get("residual_weight", 1.0)
            == args.residual_weight
        ):
            print(f"[resume] {run_id}", flush=True)
            return payload["metrics"]
    run_dir.mkdir(parents=True, exist_ok=True)

    rank, name, ons_id = ranked_assets(
        source, [asset_rank], selection_end=args.confirmation_start
    )[0]
    asset = load_asset_series(source, rank, name, ons_id)
    choice = load_filter_choice(args.panel_dir, source, asset_rank)
    transform = identity_window if condition == "raw" else transform_for_filter(choice)
    split_values = asset.values
    split_kwargs: dict[str, float] = {}
    if args.protocol_evaluation:
        # Nested development split in full-series fractions: 55% train,
        # 15% inner validation, 15% outer protocol evaluation, 15% untouched
        # final test. Fractions below are relative to the 85% development slice.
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
    splits = make_purged_forecast_splits(
        split_values,
        lookback=args.lookback,
        horizon=horizon,
        transform=transform,
        **split_kwargs,
    )
    raw_splits = make_purged_forecast_splits(
        split_values,
        lookback=args.lookback,
        horizon=horizon,
        transform=identity_window,
        **split_kwargs,
    )
    training_splits = splits
    target_mean: float
    target_scale: float
    if args.residual_anchor == "none":
        train_loader, validation_loader, test_loader, mean, scale = make_loaders(
            training_splits, seed
        )
        target_mean, target_scale = mean, scale
    else:
        training_splits = residualize_splits(
            splits,
            raw_splits,
            horizon=horizon,
            anchor=args.residual_anchor,
        )
        (
            train_loader,
            validation_loader,
            test_loader,
            mean,
            scale,
            target_mean,
            target_scale,
        ) = make_residual_loaders(training_splits, seed)
    set_seed(seed)
    # Confirmatory runs must fail rather than silently use a nondeterministic
    # CUDA kernel. Serial phase-1 evaluation also prevents shared-RNG races.
    torch.use_deterministic_algorithms(True)
    trainer = DARTSTrainer(
        input_dim=1,
        hidden_dims=[32, 64],
        forecast_horizon=horizon,
        seq_length=args.lookback,
        device=args.device,
        all_ops=[
            "Identity",
            "ResidualMLP",
            "TimeConv",
            "TCN",
            "Fourier",
            "GRN",
            "Wavelet",
        ],
        arch_modes=["encoder_decoder"],
        apply_revin_output_denorm=args.residual_anchor == "none",
    )
    started = time.perf_counter()
    final_restart_seeds = [
        seed * 10_000 + offset for offset in range(final_seed_count)
    ]
    results = trainer.multi_fidelity_search(
        train_loader,
        validation_loader,
        # The search API reports on its third loader after phase 5. Reusing
        # validation here keeps the held-out test split blind until the one
        # explicit prediction call below.
        validation_loader,
        num_candidates=args.num_candidates,
        top_k=args.top_k,
        search_epochs=args.search_epochs,
        final_epochs=args.final_epochs,
        max_samples=16,
        max_workers=args.phase1_workers,
        retrain_final_from_scratch=not args.warm_start_only,
        final_restart_seeds=final_restart_seeds,
        final_include_warm_start=args.include_warm_start,
        final_warm_start_seed=seed * 10_000 + 9_999,
        discrete_arch_threshold=0.25,
        use_amp=True,
        phase1_progress=False,
        phase3_rung_epochs=args.phase3_rung_epochs,
        phase3_train_max_batches=64,
        phase3_val_max_batches=32,
        phase3_verbose=False,
    )
    selection_final_results = results["final_results"]
    refit_summary: dict[str, Any] = {
        "enabled": args.refit_train_validation and not args.validation_only
    }
    if refit_summary["enabled"]:
        selection_info = selection_final_results["training_info"]
        refit_epochs = int(selection_info["best_epoch"])
        refit_seed = seed * 10_000 + 19_999
        set_seed(refit_seed)
        refit_train_loader, refit_evaluation_loader = make_combined_refit_loaders(
            training_splits,
            mean=mean,
            scale=scale,
            target_mean=target_mean,
            target_scale=target_scale,
            seed=refit_seed,
        )
        refit_results = trainer.train_final_model(
            model=copy.deepcopy(results["best_candidate"]["model"]),
            train_loader=refit_train_loader,
            val_loader=refit_evaluation_loader,
            # This internal report never receives the outer protocol block or
            # held-out test; the explicit prediction below accesses it once.
            test_loader=refit_evaluation_loader,
            epochs=refit_epochs,
            learning_rate=5e-4,
            weight_decay=1e-5,
            patience=refit_epochs + 1,
            use_amp=True,
            use_swa=False,
            restore_best_at_end=False,
        )
        results["final_model"] = refit_results["model"]
        refit_summary.update(
            {
                "seed": refit_seed,
                "epochs": refit_epochs,
                "n_windows": len(refit_train_loader.dataset),
                "initialization": "searched_fixed_architecture",
                "restore_best_at_end": False,
            }
        )
    wall_seconds = time.perf_counter() - started
    evaluation_loader = (
        validation_loader if args.validation_only else test_loader
    )
    training_evaluation_partition = (
        training_splits.validation if args.validation_only else training_splits.test
    )
    learned_prediction = predict(
        results["final_model"],
        evaluation_loader,
        args.device,
        target_mean,
        target_scale,
    )
    raw_evaluation_partition = (
        raw_splits.validation if args.validation_only else raw_splits.test
    )
    evaluation_target_indices = raw_evaluation_partition.target_indices
    target_start = pd.Timestamp(
        asset.timestamps[int(evaluation_target_indices.min())]
    ).isoformat()
    target_end = pd.Timestamp(
        asset.timestamps[int(evaluation_target_indices.max())]
    ).isoformat()
    anchor_prediction = None
    if args.residual_anchor == "none":
        prediction = learned_prediction
        evaluation_partition = training_evaluation_partition
    else:
        anchor_prediction = anchor_predictions(
            raw_evaluation_partition.inputs,
            horizon,
            args.residual_anchor,
        )
        prediction = anchor_prediction + args.residual_weight * learned_prediction
        evaluation_partition = raw_evaluation_partition
    persistence = persistence_predictions(
        raw_evaluation_partition.inputs,
        horizon,
    )
    finite_prediction = np.isfinite(prediction)
    nonfinite_values = int((~finite_prediction).sum())
    nonfinite_origins = int((~finite_prediction.all(axis=1)).sum())
    if nonfinite_values and args.nonfinite_policy == "error":
        raise ValueError(
            f"prediction contains {nonfinite_values} non-finite values across "
            f"{nonfinite_origins} origins"
        )
    if nonfinite_values:
        metric_names = (
            "mse",
            "rmse",
            "mae",
            "mae_skill_vs_persistence",
            "rmse_skill_vs_persistence",
            "ramp_threshold",
            "ramp_count",
            "ramp_mae",
            "ramp_direction_accuracy",
            "mean_loss_advantage",
            "dm_statistic",
            "p_value",
            "n_pairs",
            "newey_west_lag",
        )
        metrics = {name: float("nan") for name in metric_names}
        paired_loss = np.full(len(prediction), np.nan, dtype=np.float64)
    else:
        metrics, paired_loss = evaluate_prediction(
            actual=evaluation_partition.targets,
            predicted=prediction,
            persistence=persistence,
            horizon=horizon,
        )
    best = results["best_candidate"]
    candidate = json_safe(best.get("candidate", {}))
    final_discrete_architecture = json_safe(results["final_discrete_architecture"])
    architecture_summary = json_safe(
        ArchitectureInspector(results["final_model"]).summary()
    )
    retained_operations = extract_discrete_operations(architecture_summary.get("cells", []))
    row = {
        "source": source,
        "asset_rank": asset_rank,
        "asset": name,
        "ons_id": ons_id,
        "horizon": horizon,
        "condition": condition,
        "model": "dtarts",
        "seed": seed,
        "evaluation_partition": (
            "protocol_evaluation"
            if args.protocol_evaluation
            else "validation"
            if args.validation_only
            else "test"
        ),
        "n_train_windows": len(splits.train.inputs),
        "n_validation_windows": len(splits.validation.inputs),
        "n_test_windows": len(splits.test.inputs),
        "test_target_start": target_start,
        "test_target_end": target_end,
        "target_unit": "MW",
        "wall_seconds": wall_seconds,
        "gpu_hours": wall_seconds / 3600.0,
        "device": args.device,
        "num_candidates": args.num_candidates,
        "top_k": args.top_k,
        "search_epochs": args.search_epochs,
        "final_epochs": args.final_epochs,
        "best_validation_loss": float(best.get("val_loss", np.nan)),
        "final_validation_loss": float(
            results["final_results"]["training_info"]["best_val_loss"]
        ),
        "final_initialization": (
            "searched_train_validation_refit"
            if refit_summary["enabled"]
            else str(selection_final_results.get("initialization", "unknown"))
        ),
        "final_initialization_seed": refit_summary.get(
            "seed", selection_final_results.get("restart_seed")
        ),
        "nonfinite_prediction_values": nonfinite_values,
        "nonfinite_prediction_origins": nonfinite_origins,
        "nonfinite_policy": args.nonfinite_policy,
        "residual_anchor": args.residual_anchor,
        "residual_weight": args.residual_weight,
        **metrics,
    }
    np.savez_compressed(
        run_dir / "predictions.npz",
        origins=evaluation_partition.origins,
        target_indices=evaluation_partition.target_indices,
        actual=evaluation_partition.targets,
        predicted=prediction,
        learned_prediction=learned_prediction,
        anchor_prediction=(
            np.empty((0, horizon), dtype=np.float64)
            if anchor_prediction is None
            else anchor_prediction
        ),
        finite_prediction=finite_prediction,
        per_origin_mae=paired_loss,
    )
    payload = {
        "completed": True,
        "metrics": row,
        "candidate": candidate,
        "candidate_operation_pool": candidate.get("selected_ops", []),
        "selected_ops": retained_operations,
        "final_discrete_architecture": final_discrete_architecture,
        "architecture_summary": architecture_summary,
        "final_config": json_safe(results.get("final_config")),
        "search_config": {
            **json_safe(results.get("search_config", {})),
            "residual_anchor": args.residual_anchor,
            "residual_weight": args.residual_weight,
        },
        "filter": json_safe(choice.__dict__),
        "final_validation_metrics_normalized": json_safe(
            results.get("final_results", {}).get("final_metrics", {})
        ),
        "final_restart_summary": json_safe(results.get("final_restart_summary", [])),
        "final_refit": json_safe(refit_summary),
        "test_access_policy": (
            "held-out test excluded; protocol scored on nested outer validation"
            if args.protocol_evaluation
            else "held-out test not accessed"
            if args.validation_only
            else "held-out test evaluated once after validation-only search and "
            "final-training selection"
        ),
    }
    result_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if nonfinite_values:
        print(
            f"{run_id}: archived {nonfinite_values} non-finite predictions "
            f"across {nonfinite_origins} origins, wall={wall_seconds:.1f}s",
            flush=True,
        )
    else:
        print(
            f"{run_id}: MAE={metrics['mae']:.3f} MW, "
            f"RMSE={metrics['rmse']:.3f} MW, wall={wall_seconds:.1f}s",
            flush=True,
        )
    return row


def write_summaries(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    metrics = pd.DataFrame(rows).sort_values(
        ["source", "horizon", "condition", "seed"]
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    group_columns = ["source", "asset", "ons_id", "horizon", "condition", "model"]
    summary = (
        metrics.groupby(group_columns)[
            ["mae", "rmse", "mse", "mae_skill_vs_persistence", "wall_seconds", "gpu_hours"]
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

    stability_rows = []
    for keys, group in metrics.groupby(["source", "horizon", "condition"]):
        operation_counts: Counter[str] = Counter()
        signature_counts: Counter[str] = Counter()
        for _, row in group.iterrows():
            result_path = (
                output_dir
                / "runs"
                / f"{row['source']}_r{int(row['asset_rank'])}_h{int(row['horizon'])}_{row['condition']}_s{int(row['seed'])}"
                / "result.json"
            )
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            operation_counts.update(str(op) for op in payload.get("selected_ops", []))
            signature_counts.update([
                json.dumps(
                    payload.get("architecture_summary", {}),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ])
        for operation, count in sorted(operation_counts.items()):
            stability_rows.append({
                "source": keys[0],
                "horizon": keys[1],
                "condition": keys[2],
                "operation": operation,
                "selection_count": count,
                "selection_frequency": count / len(group),
                "n_seeds": len(group),
            })
        for signature, count in signature_counts.items():
            stability_rows.append({
                "source": keys[0],
                "horizon": keys[1],
                "condition": keys[2],
                "operation": "__exact_architecture__",
                "selection_count": count,
                "selection_frequency": count / len(group),
                "n_seeds": len(group),
                "architecture_signature": signature,
            })
    pd.DataFrame(stability_rows).to_csv(
        output_dir / "architecture_stability.csv", index=False
    )


def main() -> int:
    args = parse_args()
    configure_source_paths(hydro_path=args.hydro_path, solar_path=args.solar_path)
    args.panel_dir = args.panel_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    manifest = {
        "command": os.sys.argv,
        "git_revision": git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "completed": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    rows = []
    for source in args.sources:
        for horizon in args.horizons:
            for condition in args.conditions:
                for seed in args.seeds:
                    rows.append(
                        run_one(
                            source=source,
                            asset_rank=args.asset_rank,
                            horizon=horizon,
                            condition=condition,
                            seed=seed,
                            args=args,
                        )
                    )
                    write_summaries(args.output_dir, rows)
    write_summaries(args.output_dir, rows)
    manifest["completed"] = True
    manifest["n_runs"] = len(rows)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
