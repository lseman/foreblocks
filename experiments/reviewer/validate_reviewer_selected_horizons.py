#!/usr/bin/env python3
"""Require selected DTARTS to beat the strongest fixed model in every gate cell."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("estudo_rebeca")
SUMMARY_PATH = ROOT / "reviewer_protocol_gate_summary.json"
BASELINES_PATH = ROOT / "reviewer_protocol_gate_baselines_all" / "metrics.csv"
OTHER_HORIZONS_PATH = ROOT / "reviewer_protocol_gate_selected_horizons" / "metrics.csv"
H5_DIRECTORIES = {
    "asha": ROOT / "reviewer_protocol_gate_asha",
    "full_finalists": ROOT / "reviewer_protocol_gate_full_finalists",
    "full10": ROOT / "reviewer_protocol_gate_full10",
}


def main() -> int:
    selection = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))[
        "selected_schedule"
    ]
    h5 = pd.read_csv(H5_DIRECTORIES[selection] / "metrics.csv")
    other = pd.read_csv(OTHER_HORIZONS_PATH)
    dtarts = pd.concat([h5, other], ignore_index=True)
    dtarts = dtarts[dtarts["evaluation_partition"] == "protocol_evaluation"]
    dtarts_mean = (
        dtarts.groupby(["source", "horizon", "condition"])["mae"]
        .mean()
        .rename("dtarts_mae")
        .reset_index()
    )

    baselines = pd.read_csv(BASELINES_PATH)
    baseline_mean = (
        baselines.groupby(["source", "horizon", "condition", "model"])["mae"]
        .mean()
        .reset_index()
    )
    best = baseline_mean.loc[
        baseline_mean.groupby(["source", "horizon", "condition"])["mae"].idxmin()
    ].rename(columns={"model": "best_baseline", "mae": "best_baseline_mae"})
    comparison = dtarts_mean.merge(
        best,
        on=["source", "horizon", "condition"],
        validate="one_to_one",
    )
    comparison["skill_vs_best_baseline"] = (
        1.0 - comparison["dtarts_mae"] / comparison["best_baseline_mae"]
    )
    passed = len(comparison) == 6 and bool(
        (comparison["skill_vs_best_baseline"] > 0.0).all()
    )
    report = {
        "selected_schedule": selection,
        "criterion": "positive mean-seed MAE skill in all six source-horizon cells",
        "passed": passed,
        "minimum_skill": float(comparison["skill_vs_best_baseline"].min()),
        "mean_skill": float(comparison["skill_vs_best_baseline"].mean()),
        "cells": comparison.to_dict(orient="records"),
    }
    output = ROOT / "reviewer_protocol_all_horizons_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
