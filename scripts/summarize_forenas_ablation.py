#!/usr/bin/env python3
"""Summarize budget-matched ForeNAS results and held-out hardware calibration."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


METRICS = {
    "mse": "Test MSE",
    "mae": "Test MAE",
    "search_seconds": "Search s",
    "search_gpu_hours": "Search GPU-hours",
    "gpu_hours": "Total GPU-hours",
    "peak_vram_bytes": "Peak MiB",
    "latency_ms": "Latency ms",
    "ranking_spearman": "Spearman",
    "screening_top_k_recall": "Screening recall",
}


def indexed_runs(path):
    runs = {}
    for row in json.loads(path.read_text())["runs"]:
        key = (row["seed"], row.get("horizon") or 4, tuple(row.get("fold_boundaries") or ()))
        if key in runs:
            raise ValueError(f"duplicate benchmark run in {path}: {key}")
        runs[key] = row
    return runs


def in_budget(row):
    return bool(row.get("search_budget") and row["search_budget"]["within_tolerance"])


def terminal_recall(row):
    values = row.get("rung_top_k_recall") or []
    return values[-1] if values else None


def summarize(values):
    if not values:
        return "—"
    mean = statistics.mean(values)
    if len(values) == 1:
        return f"{mean:.4g}"
    return f"{mean:.4g} ± {statistics.stdev(values):.3g}"


def metrics_for(rows):
    cells = []
    for field in METRICS:
        divisor = 1024 ** 2 if field == "peak_vram_bytes" else 1
        cells.append(summarize([row[field] / divisor for row in rows if row.get(field) is not None]))
    return cells + [summarize([
        score for row in rows if (score := terminal_recall(row)) is not None
    ])]


def paired_summary(directory, horizon=None):
    control = indexed_runs(directory / "control.json")
    if horizon is not None:
        control = {key: row for key, row in control.items() if key[1] == horizon}
    yield (
        "| Arm | Matched pairs | Δ MSE vs paired control | "
        + " | ".join(METRICS.values())
        + " | Last-rung recall |"
    )
    yield "| --- | ---: | ---: | " + " | ".join(["---:"] * (len(METRICS) + 1)) + " |"
    for path in sorted(directory.glob("*.json"), key=lambda item: (item.stem != "control", item.stem)):
        runs = indexed_runs(path)
        common = control.keys() & runs.keys()
        paired = [key for key in sorted(common) if in_budget(control[key]) and in_budget(runs[key])]
        rows = [runs[key] for key in paired]
        delta_mse = [runs[key]["mse"] - control[key]["mse"] for key in paired]
        cells = [
            path.stem, f"{len(paired)}/{len(control)}", summarize(delta_mse), *metrics_for(rows),
        ]
        yield "| " + " | ".join(cells) + " |"


def seed_effects(directory):
    """Use identical origin/horizon coverage across seeds when reporting variability."""
    control = indexed_runs(directory / "control.json")
    seeds = sorted({key[0] for key in control})
    locations = {(key[1], key[2]) for key in control}
    yield "| Arm | Common origin–horizon cases | " + " | ".join(
        f"Seed {seed} paired Δ MSE" for seed in seeds
    ) + " | Test MSE SD across seeds |"
    yield "| --- | ---: | " + " | ".join(["---:"] * (len(seeds) + 1)) + " |"
    for path in sorted(directory.glob("*.json"), key=lambda item: (item.stem != "control", item.stem)):
        runs = indexed_runs(path)
        covered = sorted(
            location for location in locations
            if all(
                (seed, *location) in control and (seed, *location) in runs
                and in_budget(control[(seed, *location)]) and in_budget(runs[(seed, *location)])
                for seed in seeds
            )
        )
        candidate_mse = [
            statistics.mean(runs[(seed, *location)]["mse"] for location in covered)
            for seed in seeds
        ] if covered else []
        deltas = [
            f"{mse - statistics.mean(control[(seed, *location)]['mse'] for location in covered):.4g}"
            for seed, mse in zip(seeds, candidate_mse)
        ] if covered else ["—"] * len(seeds)
        std = f"{statistics.stdev(candidate_mse):.4g}" if len(candidate_mse) > 1 else "—"
        yield "| " + " | ".join([path.stem, str(len(covered)), *deltas, std]) + " |"


def audit_panel(directory):
    """List case coverage and budget matches for the five required arms."""
    control = indexed_runs(directory / "control.json")
    yield "| Arm | Completed / planned | In-budget pairs | Pairs by horizon |"
    yield "| --- | ---: | ---: | --- |"
    expected = ("control", "fair", "screening", "latency", "memory")
    control_payload = json.loads((directory / "control.json").read_text())
    control_dataset = control_payload.get("dataset")
    settings = control_payload["settings"]
    if control_dataset is None:
        planned = len(settings["seeds"])
    else:
        planned = len(settings["seeds"]) * len(settings["horizons"]) * settings["origins"]
    for arm in expected:
        path = directory / f"{arm}.json"
        if not path.exists():
            yield f"| {arm} | 0/{planned} | 0 | — |"
            continue
        payload = json.loads(path.read_text())
        if payload.get("dataset") != control_dataset:
            raise ValueError(f"dataset does not match the control in {path}")
        runs = indexed_runs(path)
        for case, run in runs.items():
            if len(run.get("reference_fits", {})) != settings["candidates"]:
                raise ValueError(f"missing reference pools in {path}: {case}")
            for fits in run["reference_fits"].values():
                identities = {json.dumps(fit["genotype"], sort_keys=True) for fit in fits}
                if len(identities) != settings["reference_genotypes"]:
                    raise ValueError(f"missing or duplicate reference genotype in {path}: {case}")
        pairs = [case for case in control.keys() & runs.keys()
                 if in_budget(control[case]) and in_budget(runs[case])]
        coverage = ", ".join(
            f"{horizon}: {sum(case[1] == horizon for case in pairs)}"
            for horizon in sorted({case[1] for case in control})
        )
        yield f"| {arm} | {len(runs)}/{planned} | {len(pairs)} | {coverage} |"


def cutoff_summary(directory):
    """Compare final promotion recall and reference loss regret on matched cases."""
    control = indexed_runs(directory / "control.json")
    yield "| Rule | Matched pairs | Final recall | Paired Δ recall | Winner retention | Reference loss regret | Paired Δ test MSE | Paired Δ test MAE |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for rule in ("control", "proxy", "fixed"):
        path = directory / f"{rule}.json"
        if not path.exists():
            continue
        runs = indexed_runs(path)
        pairs = [(runs[key], control[key]) for key in sorted(runs.keys() & control.keys())
                 if in_budget(runs[key]) and in_budget(control[key])]
        recall, recall_delta, retained, regret, mse_delta, mae_delta = (
            [] for _ in range(6)
        )
        for row, base in pairs:
            refs = row["reference_scores"]
            finalists = row["promotion_decisions"]["training_rungs"][-1]["promoted_candidate_ids"]
            best = max(refs.values())
            best_retained = max(refs[str(candidate)] for candidate in finalists)
            recall.append(terminal_recall(row))
            recall_delta.append(terminal_recall(row) - terminal_recall(base))
            retained.append(float(best_retained == best))
            regret.append(best - best_retained)
            mse_delta.append(row["mse"] - base["mse"])
            mae_delta.append(row["mae"] - base["mae"])
        statistics_cells = [
            summarize(values) for values in (recall, recall_delta, retained, regret, mse_delta, mae_delta)
        ]
        yield "| " + " | ".join([rule, f"{len(pairs)}/{len(control)}", *statistics_cells]) + " |"


def cross_dataset_effects(root):
    """Print effects as paired changes relative to each dataset's own control."""
    yield "| Dataset | Arm | Pairs | Δ test MSE % | Δ test MAE % | Δ latency % | Δ peak MiB | Δ last-rung recall |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    fields = ("mse", "mae", "latency_ms")
    for control_path in sorted(root.glob("*/control.json")):
        control = indexed_runs(control_path)
        for path in sorted(control_path.parent.glob("*.json")):
            if path == control_path:
                continue
            runs = indexed_runs(path)
            paired = [
                (runs[key], control[key]) for key in sorted(control.keys() & runs.keys())
                if in_budget(control[key]) and in_budget(runs[key])
            ]
            changes = [
                summarize([100 * (arm[field] / base[field] - 1) for arm, base in paired
                           if arm.get(field) is not None and base.get(field)])
                for field in fields
            ]
            memory = summarize([
                (arm["peak_vram_bytes"] - base["peak_vram_bytes"]) / 1024 ** 2
                for arm, base in paired
                if arm.get("peak_vram_bytes") is not None and base.get("peak_vram_bytes") is not None
            ])
            recall = summarize([
                terminal_recall(arm) - terminal_recall(base)
                for arm, base in paired
                if terminal_recall(arm) is not None and terminal_recall(base) is not None
            ])
            yield "| " + " | ".join([
                control_path.parent.name, path.stem, f"{len(paired)}/{len(control)}",
                *changes, memory, recall,
            ]) + " |"


def hardware_summary(path):
    by_size = {}
    for row in json.loads(path.read_text())["runs"]:
        for size, calibration in row["deployment_calibration"].items():
            by_size.setdefault(int(size), []).append(calibration)
    yield "| Batch | Latency MAE raw ms | Latency MAE calibrated ms | VRAM MAE raw MiB | VRAM MAE calibrated MiB | Frontier sizes by seed |"
    yield "| ---: | ---: | ---: | ---: | ---: | --- |"
    for size, rows in sorted(by_size.items()):
        errors = []
        for metric, scale in (("latency_predictions", 1), ("memory_predictions", 1024 ** 2)):
            predictions = [prediction for row in rows for prediction in row[metric]]
            for source in ("raw", "calibrated"):
                errors.append(statistics.mean(
                    abs(prediction[source] - prediction["measured"]) / scale
                    for prediction in predictions
                ) if predictions else None)
        cells = [str(size), *("—" if value is None else f"{value:.4g}" for value in errors),
                 ", ".join(str(len(row["validation_pareto_frontier"])) for row in rows)]
        yield "| " + " | ".join(cells) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hardware", action="store_true")
    mode.add_argument("--by-horizon", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--seed-effects", action="store_true")
    mode.add_argument("--across-datasets", action="store_true")
    mode.add_argument("--cutoff", action="store_true")
    args = parser.parse_args()
    if args.cutoff:
        print("\n".join(cutoff_summary(args.source)))
    elif args.across_datasets:
        print("\n".join(cross_dataset_effects(args.source)))
    elif args.seed_effects:
        print("\n".join(seed_effects(args.source)))
    elif args.audit:
        print("\n".join(audit_panel(args.source)))
    elif args.by_horizon:
        horizons = sorted({key[1] for key in indexed_runs(args.source / "control.json")})
        for horizon in horizons:
            print(f"## Horizon {horizon}\n")
            print("\n".join(paired_summary(args.source, horizon)))
            print()
    else:
        lines = hardware_summary(args.source) if args.hardware else paired_summary(args.source)
        print("\n".join(lines))


if __name__ == "__main__":
    main()
