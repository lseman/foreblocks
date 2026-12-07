#!/usr/bin/env python3
"""Verify identical-seed reviewer runs and emit a machine-readable report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument(
        "--run-id",
        help="Compare this run directory when either root contains multiple runs.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def run_directory(root: Path, run_id: str | None = None) -> Path:
    if run_id is not None:
        selected = root / "runs" / run_id
        if not (selected / "result.json").is_file():
            raise ValueError(f"missing completed run {run_id} under {root}")
        return selected
    runs = sorted((root / "runs").glob("*/result.json"))
    if len(runs) != 1:
        raise ValueError(f"expected exactly one completed run under {root}")
    return runs[0].parent


def main() -> int:
    args = parse_args()
    first = run_directory(args.first, args.run_id)
    second = run_directory(args.second, args.run_id)
    first_result = json.loads((first / "result.json").read_text(encoding="utf-8"))
    second_result = json.loads((second / "result.json").read_text(encoding="utf-8"))
    with np.load(first / "predictions.npz") as payload:
        first_prediction = payload["predicted"]
    with np.load(second / "predictions.npz") as payload:
        second_prediction = payload["predicted"]
    report = {
        "run_id_equal": first.name == second.name,
        "architecture_equal": (
            first_result["final_discrete_architecture"]
            == second_result["final_discrete_architecture"]
        ),
        "selected_operations_equal": (
            first_result["selected_ops"] == second_result["selected_ops"]
        ),
        "predictions_bitwise_equal": bool(
            np.array_equal(first_prediction, second_prediction)
        ),
        "maximum_absolute_prediction_difference": float(
            np.max(np.abs(first_prediction - second_prediction))
        ),
        "mae": [
            first_result["metrics"]["mae"],
            second_result["metrics"]["mae"],
        ],
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all(
        report[key]
        for key in (
            "run_id_equal",
            "architecture_equal",
            "selected_operations_equal",
            "predictions_bitwise_equal",
        )
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
