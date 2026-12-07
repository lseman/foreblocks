#!/usr/bin/env python3
"""Evaluate a frozen causal gate once on the untouched ONS period."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test,
    forecast_metrics,
)
from select_causal_anchor_gate import (
    HORIZONS,
    MODELS,
    SEEDS,
    SOURCES,
    STOCHASTIC,
    baseline_paths,
    causal_gate,
    dtarts_paths,
    load_ensemble,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_causal_gate_development/frozen_protocol.json"
        ),
    )
    parser.add_argument(
        "--baselines",
        type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_baselines"),
    )
    parser.add_argument(
        "--dtarts",
        type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_dtarts"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_confirmation"),
    )
    return parser.parse_args()


def verify_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    recorded = protocol.pop("sha256")
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    computed = hashlib.sha256(canonical).hexdigest()
    if computed != recorded:
        raise ValueError(f"frozen protocol hash mismatch: {computed} != {recorded}")
    protocol["sha256"] = recorded
    return protocol


def main() -> int:
    args = parse_args()
    protocol = verify_protocol(args.protocol)
    gate = protocol["gate"]
    rows: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    # The training runner used fractional split boundaries. Its first archived
    # origin is one sample early because the exact calendar fraction rounded
    # downward before floor(). The declared confirmation begins at observation
    # 8016 (2025-12-01 00:00), so that boundary-crossing origin is excluded.
    confirmation_origin_min = 8016

    for source in SOURCES:
        for horizon in HORIZONS:
            key = f"{source}_h{horizon}_raw"
            actual, dtarts, origins, target_indices = load_ensemble(
                dtarts_paths(args.dtarts, source, horizon)
            )
            keep = origins >= confirmation_origin_min
            actual = actual[keep]
            dtarts = dtarts[keep]
            origins = origins[keep]
            target_indices = target_indices[keep]
            baselines: dict[str, np.ndarray] = {}
            for model in MODELS:
                b_actual, prediction, b_origins, b_indices = load_ensemble(
                    baseline_paths(args.baselines, source, horizon, model)
                )
                if not (
                    np.array_equal(actual, b_actual[keep])
                    and np.array_equal(origins, b_origins[keep])
                    and np.array_equal(target_indices, b_indices[keep])
                ):
                    raise ValueError(f"unaligned confirmation artifacts for {key}/{model}")
                baselines[model] = prediction[keep]

            anchor_model = protocol["anchors"][key]
            anchor = baselines[anchor_model]
            invalid_origins = ~np.isfinite(dtarts).all(axis=1)
            if invalid_origins.any():
                dtarts = dtarts.copy()
                # Numerical safety policy fixed before any confirmation loss
                # was computed: an invalid member ensemble abstains for the
                # complete origin and delegates to the frozen anchor.
                dtarts[invalid_origins] = anchor[invalid_origins]
            predicted, weights = causal_gate(
                actual,
                dtarts,
                anchor,
                origins,
                target_indices,
                window=int(gate["window"]),
                cap=float(gate["cap"]),
                minimum_feedback=int(gate["minimum_feedback"]),
            )
            metrics = forecast_metrics(actual, predicted)
            baseline_mae = {
                model: float(np.abs(actual - baseline).mean())
                for model, baseline in baselines.items()
            }
            anchor_loss = np.abs(actual - anchor).mean(axis=1)
            method_loss = np.abs(actual - predicted).mean(axis=1)
            dm = diebold_mariano_test(method_loss, anchor_loss, horizon=horizon)
            row = {
                "source": source,
                "horizon": horizon,
                "anchor_model": anchor_model,
                **metrics,
                **{f"{model}_mae": value for model, value in baseline_mae.items()},
                "skill_vs_anchor": 1.0 - metrics["mae"] / baseline_mae[anchor_model],
                "skill_vs_best_baseline": 1.0 - metrics["mae"] / min(baseline_mae.values()),
                "beats_every_baseline": metrics["mae"] < min(baseline_mae.values()),
                "mean_dtarts_weight": float(weights.mean()),
                "zero_weight_fraction": float(np.mean(weights == 0.0)),
                "numerical_fallback_origins": int(invalid_origins.sum()),
                "numerical_fallback_fraction": float(invalid_origins.mean()),
                **dm,
            }
            rows.append(row)
            np.savez_compressed(
                prediction_dir / f"{key}.npz",
                actual=actual,
                predicted=predicted,
                dtarts_ensemble=dtarts,
                anchor_ensemble=anchor,
                selected_weights=weights,
                origins=origins,
                target_indices=target_indices,
                per_origin_mae=method_loss,
                anchor_per_origin_mae=anchor_loss,
            )

    frame = pd.DataFrame(rows).sort_values(["source", "horizon"])
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    report = {
        "protocol_sha256": protocol["sha256"],
        "confirmation_period": protocol["confirmation_period"],
        "confirmation_origin_min": confirmation_origin_min,
        "excluded_preboundary_origins_per_cell": 1,
        "evaluated_once": True,
        "passed_all_planned_anchors": bool((frame["skill_vs_anchor"] > 0.0).all()),
        "passed_all_baselines": bool(frame["beats_every_baseline"].all()),
        "minimum_skill_vs_anchor": float(frame["skill_vs_anchor"].min()),
        "minimum_skill_vs_best_baseline": float(frame["skill_vs_best_baseline"].min()),
        "mean_skill_vs_best_baseline": float(frame["skill_vs_best_baseline"].mean()),
        "cells": frame.to_dict(orient="records"),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
