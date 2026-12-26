#!/usr/bin/env python3
"""Run a fixed Hydro H5 or H10 seed extension and report all comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test,
    forecast_metrics,
)


ORIGINAL = Path("estudo_rebeca/reviewer_focused_hydro_confirmation")
NEW_SEEDS = (37, 53, 71)
ALL_SEEDS = (11, 23, *NEW_SEEDS)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def output_root(horizon: int) -> Path:
    return Path(f"estudo_rebeca/reviewer_hydro_h{horizon}_seed_sensitivity")


def summarize(horizon: int = 10) -> pd.DataFrame:
    root = output_root(horizon)
    original_metrics = pd.read_csv(ORIGINAL / "evaluation/metrics.csv")
    matching = original_metrics.loc[original_metrics["horizon"] == horizon]
    if len(matching) != 1:
        raise ValueError(f"expected one original comparison at H={horizon}")
    plan = matching.iloc[0]
    weight = float(plan["dtarts_weight"])
    comparator = str(plan["best_baseline_model"])
    frozen = load_npz(ORIGINAL / f"evaluation/predictions/hydro_h{horizon}_raw.npz")
    reference = load_npz(
        ORIGINAL / f"baselines/predictions/hydro_r1_h{horizon}_raw_{comparator}_sdet.npz"
    )
    actual, anchor = frozen["actual"], frozen["anchor_prediction"]
    for field in ("actual", "origins", "target_indices"):
        if not np.array_equal(frozen[field], reference[field]):
            raise ValueError(f"unaligned fixed baseline: {field}")
    base_mae = forecast_metrics(actual, reference["predicted"])["mae"]
    base_loss = np.abs(actual - reference["predicted"]).mean(axis=1)
    rows = []
    for seed in ALL_SEEDS:
        parent = ORIGINAL / "dtarts" if seed in (11, 23) else root / "dtarts"
        run = parent / "runs" / f"hydro_r1_h{horizon}_raw_s{seed}"
        payload = json.loads((run / "result.json").read_text())
        validation = float(payload["metrics"]["final_validation_loss"])
        if not np.isfinite(validation):
            raise ValueError(f"nonfinite validation score for seed {seed}")
        member = load_npz(run / "predictions.npz")
        for field in ("actual", "origins", "target_indices"):
            if not np.array_equal(frozen[field], member[field]):
                raise ValueError(f"unaligned seed {seed}: {field}")
        learned = member["predicted"]
        finite = bool(np.isfinite(learned).all())
        row = {
            "seed": seed,
            "validation_loss": validation,
            "finite_predictions": finite,
            "learned_mae": None,
            "combined_mae": None,
            "combined_rmse": None,
            "baseline_mae": base_mae,
            "skill_pct": None,
            "dm_statistic": None,
            "nominal_p": None,
            "bonferroni_p_five_seeds": None,
        }
        if finite:
            combined = anchor + weight * (learned - anchor)
            metrics = forecast_metrics(actual, combined)
            dm = diebold_mariano_test(
                np.abs(actual - combined).mean(axis=1), base_loss, horizon=horizon,
            )
            row.update({
                "learned_mae": forecast_metrics(actual, learned)["mae"],
                "combined_mae": metrics["mae"],
                "combined_rmse": metrics["rmse"],
                "skill_pct": 100 * (1 - metrics["mae"] / base_mae),
                "dm_statistic": dm["dm_statistic"],
                "nominal_p": dm["p_value"],
                "bonferroni_p_five_seeds": min(1.0, len(ALL_SEEDS) * dm["p_value"]),
            })
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["validation_loss", "seed"])
    frame["validation_rank"] = range(1, len(frame) + 1)
    frame["selected_by_validation"] = frame["validation_rank"] == 1
    frame.to_csv(root / "all_seed_comparison.csv", index=False)
    write_json(root / "analysis.json", {
        "evaluation_role": "retrospective_seed_sensitivity",
        "selected_by": "minimum final validation loss; ascending seed tie-break",
        "selected_seed": int(frame.iloc[0]["seed"]),
        "rank_includes_original_seeds": True,
        "anchor": "original MLP ensemble",
        "learned_weight": weight,
        "comparator": comparator,
        "multiplicity_note": "Bonferroni over five seed comparisons only; does not account for wider adaptive protocol-development history",
        "invalid_prediction_policy": "report failure; do not replace seed using external losses",
        "results": rows,
    })
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=(5, 10), default=10)
    args = parser.parse_args()
    horizon = args.horizon
    root = output_root(horizon)
    root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "experiments/reviewer/run_reviewer_dtarts.py",
        "--sources", "hydro", "--asset-rank", "1", "--horizons", str(horizon),
        "--conditions", "raw", "--seeds", *map(str, NEW_SEEDS),
        "--num-candidates", "10", "--top-k", "5", "--phase1-workers", "1",
        "--search-epochs", "32", "--phase3-rung-epochs", "32",
        "--final-epochs", "50", "--final-restarts", "1",
        "--include-warm-start", "--warm-start-only", "--nonfinite-policy", "archive",
        "--confirmation-start", "2026-10-01",
        "--hydro-path", str(ORIGINAL / "data/hydro_jirau.parquet"),
        "--panel-dir", str(ORIGINAL / "baselines"),
        "--output-dir", str(root / "dtarts"),
    ]
    plan = {
        "evaluation_role": "retrospective_seed_sensitivity",
        "new_seeds": list(NEW_SEEDS), "all_ranked_seeds": list(ALL_SEEDS),
        "selection": "minimum final validation loss; ascending seed tie-break",
        "stop_rule": "complete exactly the three declared seeds; do not stop when a favorable p-value appears",
        "gpu": 0, "command": command,
        "data_sha256": hashlib.sha256((ORIGINAL / "data/hydro_jirau.parquet").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path("experiments/reviewer/run_reviewer_dtarts.py").read_bytes()).hexdigest(),
    }
    plan_path = root / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("existing seed-extension plan differs; preserve it")
    else:
        write_json(plan_path, plan)
    status_path = root / "status.json"
    status = {"started_utc": datetime.now(timezone.utc).isoformat(), "state": "running", "pid": os.getpid()}
    write_json(status_path, status)
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONPATH": "src:experiments/reviewer", "PYTHONUNBUFFERED": "1",
        "TQDM_DISABLE": "1", "MPLCONFIGDIR": "/tmp/foreblocks-mpl",
    })
    print(f"Starting H{horizon} seeds {NEW_SEEDS} on GPU 0; log: {root / 'training.log'}", flush=True)
    try:
        with (root / "training.log").open("a", buffering=1) as log:
            completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"training exited with code {completed.returncode}; inspect training.log")
        print(summarize(horizon).to_string(index=False), flush=True)
        status["state"] = "complete"
    except Exception as error:
        status.update({"state": "failed", "error": str(error)})
        raise
    finally:
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
