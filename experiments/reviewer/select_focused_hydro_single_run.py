#!/usr/bin/env python3
"""Select and freeze a single-run hydro H5/H10 correction protocol.

All inputs to this script are development artifacts.  A run is ranked by its
recorded validation loss, never by its evaluation MAE.  If the highest-ranked
run has non-finite predictions, the next validation-ranked run is used.  This
is a numerical availability rule and does not inspect target errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


HORIZONS = (5, 10)
SEEDS = (11, 23)
MODELS = ("persistence", "seasonal_naive", "ridge", "mlp", "tcn")
STOCHASTIC = {"mlp", "tcn"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--early-baselines",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_baselines_all"),
    )
    parser.add_argument(
        "--early-dtarts",
        type=Path,
        default=Path("estudo_rebeca/reviewer_dtarts_hardnorm_development_gpu0"),
    )
    parser.add_argument(
        "--recent-baselines",
        type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_baselines"),
    )
    parser.add_argument(
        "--recent-dtarts",
        type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_dtarts"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_focused_hydro_development"),
    )
    parser.add_argument(
        "--candidate-weights",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 0.75, 1.0],
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dtarts_path(root: Path, horizon: int, seed: int) -> Path:
    return root / "runs" / f"hydro_r5_h{horizon}_raw_s{seed}" / "predictions.npz"


def _result_path(root: Path, horizon: int, seed: int) -> Path:
    return root / "runs" / f"hydro_r5_h{horizon}_raw_s{seed}" / "result.json"


def _baseline_paths(root: Path, horizon: int, model: str) -> list[Path]:
    labels: tuple[int | str, ...] = SEEDS if model in STOCHASTIC else ("det",)
    return [
        root / "predictions" / f"hydro_r5_h{horizon}_raw_{model}_s{seed}.npz"
        for seed in labels
    ]


def _load_prediction(path: Path, *, origin_min: int | None = None) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        origins = payload["origins"]
        keep = np.ones(len(origins), dtype=bool)
        if origin_min is not None:
            keep = origins >= origin_min
        return {
            "actual": payload["actual"][keep],
            "predicted": payload["predicted"][keep],
            "origins": origins[keep],
            "target_indices": payload["target_indices"][keep],
        }


def _load_ensemble(paths: list[Path], *, origin_min: int | None = None) -> dict[str, np.ndarray]:
    members = [_load_prediction(path, origin_min=origin_min) for path in paths]
    reference = members[0]
    for member in members[1:]:
        for key in ("actual", "origins", "target_indices"):
            if not np.array_equal(reference[key], member[key]):
                raise ValueError(f"unaligned artifact for {key}: {paths}")
    return {
        **{key: reference[key] for key in ("actual", "origins", "target_indices")},
        "predicted": np.mean([member["predicted"] for member in members], axis=0),
    }


def validation_ranking(root: Path, horizon: int) -> list[dict[str, float | int]]:
    rows = []
    for seed in SEEDS:
        result = json.loads(_result_path(root, horizon, seed).read_text(encoding="utf-8"))
        rows.append(
            {
                "seed": seed,
                "validation_loss": float(result["metrics"]["final_validation_loss"]),
            }
        )
    return sorted(rows, key=lambda row: (row["validation_loss"], row["seed"]))


def select_finite_member(
    root: Path,
    horizon: int,
    ranking: list[dict[str, float | int]],
    *,
    origin_min: int | None = None,
) -> tuple[dict[str, np.ndarray], int, list[int]]:
    rejected: list[int] = []
    for ranked in ranking:
        seed = int(ranked["seed"])
        member = _load_prediction(
            _dtarts_path(root, horizon, seed), origin_min=origin_min
        )
        if np.isfinite(member["predicted"]).all():
            return member, seed, rejected
        rejected.append(seed)
    raise ValueError(f"no finite validation-ranked member for hydro H{horizon}")


def _canonical_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def main() -> int:
    args = parse_args()
    if any(weight <= 0.0 or weight > 1.0 for weight in args.candidate_weights):
        raise ValueError("candidate weights must lie in (0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    roots = [
        ("early", args.early_baselines, args.early_dtarts, None),
        ("recent", args.recent_baselines, args.recent_dtarts, 8016),
    ]
    cells: dict[str, Any] = {}
    for horizon in HORIZONS:
        partitions = []
        for label, baseline_root, dtarts_root, origin_min in roots:
            ranking = validation_ranking(dtarts_root, horizon)
            selected, selected_seed, rejected = select_finite_member(
                dtarts_root, horizon, ranking, origin_min=origin_min
            )
            baselines = {
                model: _load_ensemble(
                    _baseline_paths(baseline_root, horizon, model),
                    origin_min=origin_min,
                )["predicted"]
                for model in MODELS
            }
            partitions.append(
                {
                    "label": label,
                    "actual": selected["actual"],
                    "prediction": selected["predicted"],
                    "baselines": baselines,
                    "validation_ranking": ranking,
                    "selected_seed": selected_seed,
                    "rejected_nonfinite_seeds": rejected,
                }
            )

        baseline_mae = {
            model: float(
                sum(np.abs(part["actual"] - part["baselines"][model]).sum() for part in partitions)
                / sum(part["actual"].size for part in partitions)
            )
            for model in MODELS
        }
        anchor_model = min(MODELS, key=lambda model: (baseline_mae[model], model))
        weight_scores = []
        for weight in args.candidate_weights:
            absolute_error = 0.0
            observations = 0
            for part in partitions:
                anchor = part["baselines"][anchor_model]
                forecast = anchor + weight * (part["prediction"] - anchor)
                absolute_error += float(np.abs(part["actual"] - forecast).sum())
                observations += int(part["actual"].size)
            weight_scores.append(
                {"weight": float(weight), "pooled_development_mae": absolute_error / observations}
            )
        selected_weight = min(
            weight_scores,
            key=lambda row: (row["pooled_development_mae"], row["weight"]),
        )["weight"]
        cells[f"hydro_h{horizon}_raw"] = {
            "horizon": horizon,
            "anchor_model": anchor_model,
            "baseline_mae_by_model": baseline_mae,
            "candidate_weight_scores": weight_scores,
            "selected_weight": selected_weight,
            "seed_selection": "lowest final validation loss; deterministic seed tie-break",
            "numerical_policy": "use first finite member in validation-ranked order",
            "partition_audit": [
                {
                    "partition": part["label"],
                    "validation_ranking": part["validation_ranking"],
                    "selected_seed": part["selected_seed"],
                    "rejected_nonfinite_seeds": part["rejected_nonfinite_seeds"],
                }
                for part in partitions
            ],
        }

    report = {
        "method": "validation_selected_single_dtarts_residual_correction",
        "evaluation_role": "development_selection",
        "source": "hydro",
        "asset": {"rank": 5, "name": "Jirau", "ons_id": "ROUHJI"},
        "development_period_end": "2026-09-30T23:59:59",
        "confirmation_period": {
            "start": "2026-10-01T00:00:00",
            "end": "2026-10-25T23:59:59",
        },
        "post_development_outcomes_used_for_selection": False,
        "horizons": list(HORIZONS),
        "candidate_weights": [float(value) for value in args.candidate_weights],
        "cells": cells,
        "source_sha256": {
            str(path): _sha256(path)
            for path in (
                Path(__file__),
                Path("experiments/reviewer/run_reviewer_dtarts.py"),
                Path("experiments/reviewer/run_reviewer_experiments.py"),
            )
        },
    }
    report["sha256"] = _canonical_hash(report)
    destination = args.output_dir / "frozen_protocol.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
