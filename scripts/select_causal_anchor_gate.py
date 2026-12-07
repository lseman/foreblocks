#!/usr/bin/env python3
"""Select one causal DTARTS/anchor gate on development predictions only.

The former final block is development data once its outcome has been inspected.
This script pools the nested outer-development and former-final predictions,
selects the strongest baseline anchor per source/horizon on the pooled data,
and selects *one* gate configuration across every source/horizon cell.  Gate
selection maximizes the minimum MAE skill over cold-start chronological folds.
At an origin, the gate may use only losses from forecasts whose complete target
window ends before that origin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SOURCES = ("hydro", "solar")
HORIZONS = (5, 10, 15)
SEEDS = (11, 23)
MODELS = ("persistence", "seasonal_naive", "ridge", "mlp", "tcn")
STOCHASTIC = {"mlp", "tcn"}


@dataclass(frozen=True)
class Partition:
    actual: np.ndarray
    dtarts: np.ndarray
    anchors: dict[str, np.ndarray]
    origins: np.ndarray
    target_indices: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outer-baselines",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_baselines_all"),
    )
    parser.add_argument(
        "--outer-h5",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_full10"),
    )
    parser.add_argument(
        "--outer-other",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_selected_horizons"),
    )
    parser.add_argument(
        "--former-final-baselines",
        type=Path,
        default=Path("estudo_rebeca/reviewer_anchor_confirmatory_baselines"),
    )
    parser.add_argument(
        "--former-final-dtarts",
        type=Path,
        default=Path("estudo_rebeca/reviewer_anchor_confirmatory_dtarts"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_causal_gate_development"),
    )
    return parser.parse_args()


def load_ensemble(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    predictions: list[np.ndarray] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as payload:
            current = (payload["actual"], payload["origins"], payload["target_indices"])
            if reference is None:
                reference = current
            elif not all(np.array_equal(left, right) for left, right in zip(reference, current)):
                raise ValueError(f"unaligned prediction artifact: {path}")
            predictions.append(payload["predicted"])
    assert reference is not None
    return reference[0], np.mean(predictions, axis=0), reference[1], reference[2]


def dtarts_paths(root: Path, source: str, horizon: int) -> list[Path]:
    return [
        root / "runs" / f"{source}_r5_h{horizon}_raw_s{seed}" / "predictions.npz"
        for seed in SEEDS
    ]


def baseline_paths(root: Path, source: str, horizon: int, model: str) -> list[Path]:
    seeds: tuple[int | str, ...] = SEEDS if model in STOCHASTIC else ("det",)
    return [
        root / "predictions" / f"{source}_r5_h{horizon}_raw_{model}_s{seed}.npz"
        for seed in seeds
    ]


def load_partition(
    baseline_root: Path, dtarts_root: Path, source: str, horizon: int
) -> Partition:
    actual, dtarts, origins, indices = load_ensemble(
        dtarts_paths(dtarts_root, source, horizon)
    )
    anchors: dict[str, np.ndarray] = {}
    for model in MODELS:
        b_actual, prediction, b_origins, b_indices = load_ensemble(
            baseline_paths(baseline_root, source, horizon, model)
        )
        if not (
            np.array_equal(actual, b_actual)
            and np.array_equal(origins, b_origins)
            and np.array_equal(indices, b_indices)
        ):
            raise ValueError(f"unaligned {model} predictions for {source} H{horizon}")
        anchors[model] = prediction
    return Partition(actual, dtarts, anchors, origins, indices)


def causal_gate(
    actual: np.ndarray,
    dtarts: np.ndarray,
    anchor: np.ndarray,
    origins: np.ndarray,
    target_indices: np.ndarray,
    *,
    window: int,
    cap: float,
    minimum_feedback: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    weights = np.array([0.0, cap / 2.0, cap], dtype=float)
    candidate_loss = np.stack(
        [np.abs(actual - (weight * dtarts + (1.0 - weight) * anchor)).mean(axis=1)
         for weight in weights],
        axis=1,
    )
    prediction = np.empty_like(actual)
    selected = np.empty(len(actual), dtype=float)
    available_end = 0
    for row, origin in enumerate(origins):
        while available_end < row and target_indices[available_end, -1] < origin:
            available_end += 1
        start = max(0, available_end - window)
        if available_end - start < minimum_feedback:
            weight = cap
        else:
            average = candidate_loss[start:available_end].mean(axis=0)
            # np.argmin deterministically favors the anchor on exact ties.
            weight = weights[int(np.argmin(average))]
        prediction[row] = weight * dtarts[row] + (1.0 - weight) * anchor[row]
        selected[row] = weight
    return prediction, selected


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.abs(actual - predicted).mean())


def skill(actual: np.ndarray, predicted: np.ndarray, anchor: np.ndarray) -> float:
    return 1.0 - mae(actual, predicted) / mae(actual, anchor)


def main() -> int:
    args = parse_args()
    cells: dict[str, dict[str, Any]] = {}
    for source in SOURCES:
        for horizon in HORIZONS:
            key = f"{source}_h{horizon}_raw"
            outer_dtarts = args.outer_h5 if horizon == 5 else args.outer_other
            partitions = [
                load_partition(args.outer_baselines, outer_dtarts, source, horizon),
                load_partition(
                    args.former_final_baselines,
                    args.former_final_dtarts,
                    source,
                    horizon,
                ),
            ]
            pooled_anchor_mae = {
                model: sum(
                    np.abs(part.actual - part.anchors[model]).sum() for part in partitions
                ) / sum(part.actual.size for part in partitions)
                for model in MODELS
            }
            anchor_model = min(MODELS, key=lambda model: (pooled_anchor_mae[model], model))
            cells[key] = {
                "source": source,
                "horizon": horizon,
                "anchor_model": anchor_model,
                "anchor_mae_by_model": pooled_anchor_mae,
                "partitions": partitions,
            }

    candidates: list[dict[str, Any]] = []
    for window in (72, 168, 336, 720):
        for cap in (0.05, 0.10, 0.20, 0.33, 0.50):
            fold_skills: list[float] = []
            details: dict[str, list[float]] = {}
            for key, cell in cells.items():
                details[key] = []
                for partition in cell["partitions"]:
                    for indices in np.array_split(np.arange(len(partition.actual)), 4):
                        # Every fold is a cold-start pseudo-confirmation period.
                        prediction, _ = causal_gate(
                            partition.actual[indices],
                            partition.dtarts[indices],
                            partition.anchors[cell["anchor_model"]][indices],
                            partition.origins[indices],
                            partition.target_indices[indices],
                            window=window,
                            cap=cap,
                        )
                        value = skill(
                            partition.actual[indices],
                            prediction,
                            partition.anchors[cell["anchor_model"]][indices],
                        )
                        fold_skills.append(value)
                        details[key].append(value)
            candidates.append(
                {
                    "window": window,
                    "cap": cap,
                    "minimum_fold_skill": min(fold_skills),
                    "mean_fold_skill": float(np.mean(fold_skills)),
                    "fold_skills": details,
                }
            )

    selected = max(
        candidates,
        key=lambda item: (
            item["minimum_fold_skill"],
            item["mean_fold_skill"],
            -item["cap"],
            -item["window"],
        ),
    )
    plan = {
        "protocol": "global_causal_anchor_gate_v1",
        "development_period_end": "2025-11-30T23:59:59",
        "confirmation_period": {
            "start": "2025-12-01T00:00:00",
            "end": "2026-09-30T23:59:59",
        },
        "asset_rule": "generation-rank 5 determined on development data only",
        "asset_ids": {"hydro": "ROUHJI", "solar": "CJU_PI5FGID"},
        "horizons": list(HORIZONS),
        "lookback": 50,
        "dtarts_seeds": list(SEEDS),
        "gate": {
            "window": selected["window"],
            "cap": selected["cap"],
            "candidate_weights": [0.0, selected["cap"] / 2.0, selected["cap"]],
            "minimum_feedback": 24,
            "feedback_rule": "target_indices[-1] < current_origin",
            "selection_objective": "lexicographic maximum of minimum then mean chronological-fold MAE skill",
        },
        "anchors": {key: cell["anchor_model"] for key, cell in cells.items()},
        "data_sources": {
            "hydro": "https://dados.ons.org.br/dataset/geracao-usina-2",
            "solar": "https://dados.ons.org.br/dataset/restricao_coff_fotovoltaica",
        },
        "primary_metric": "MAE in MW",
        "comparators": list(MODELS),
    }
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan["sha256"] = hashlib.sha256(canonical).hexdigest()
    report = {
        "selected": selected,
        "anchors": {
            key: {
                "model": cell["anchor_model"],
                "pooled_mae_by_model": cell["anchor_mae_by_model"],
            }
            for key, cell in cells.items()
        },
        "candidate_summary": [
            {k: candidate[k] for k in ("window", "cap", "minimum_fold_skill", "mean_fold_skill")}
            for candidate in candidates
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "development_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.output_dir / "frozen_protocol.json").write_text(
        json.dumps(plan, indent=2), encoding="utf-8"
    )
    print(json.dumps({"plan": plan, "selection": selected}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
