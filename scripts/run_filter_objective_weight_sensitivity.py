#!/usr/bin/env python3
"""Retune Gaussian/Whittaker on training data under objective-weight changes."""

import argparse
import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from foreblocks.processing.auto_filter.metrics import filter_metrics
from foreblocks.processing.auto_filter.tuning import (
    _bounded_unit, _run_parametrized_filter, _suggest_filter_and_params,
    _target_band_penalty_from_diagnostics,
)
from run_reviewer_experiments import load_asset_series


DEFAULT = {"autocorrelation": .45, "iid": .20, "roughness": .15,
           "spectral": .10, "derivative": .15, "band": 10.0}


def scenarios():
    yield "default", DEFAULT.copy()
    for key in DEFAULT:
        for multiplier in (.5, 2.):
            weights = DEFAULT.copy()
            weights[key] *= multiplier
            yield f"{key}_x{multiplier:g}", weights


def search(training, weights, *, trials=24, seed=11, cache=None):
    """Match tune_filter's diagnostics and sampler, changing coefficients only."""
    if cache is None:
        cache = {}
    x = training.to_numpy(dtype=float)
    if not np.isfinite(x).all() or len(x) < 3:
        raise ValueError("training values must be finite and contain at least three observations")
    abs_mean = max(float(np.mean(np.abs(x))), 1e-12)
    original_roughness = max(float(np.std(np.diff(x))), 1e-12)
    value_scale = float(np.median(np.abs(x-np.median(x))))+1e-6
    lags = max(min(20, len(x)//5), 1)

    def objective(trial):
        name, params = _suggest_filter_and_params(trial, ("gaussian", "whittaker"), value_scale)
        key = (name, tuple(sorted(params.items())))
        if key not in cache:
            filtered = _run_parametrized_filter(name, params, training)
            metrics = dict(filter_metrics(filtered, training, use_mc_gcv=False))
            relative_mae = float((training-filtered).abs().mean())/abs_mean
            roughness_ratio = float(np.std(np.diff(filtered.to_numpy())))/original_roughness
            penalty = _target_band_penalty_from_diagnostics(
                rel_mae=relative_mae, roughness_ratio=roughness_ratio,
                derivative_corr=float(metrics["derivative_corr"]),
                rel_mae_band=(.02,.12), roughness_ratio_band=(.35,.92),
                min_derivative_corr=.90)
            cache[key] = {"filter": name, "params": params, "metrics": metrics,
                          "relative_mae": relative_mae, "roughness_ratio": roughness_ratio,
                          "band_penalty": penalty}
        diagnostics = cache[key]
        m = diagnostics["metrics"]
        components = {"autocorrelation": _bounded_unit(float(m["residual_autocorr"])/lags),
                      "iid": _bounded_unit(float(m["residual_iid"])),
                      "roughness": _bounded_unit(float(m["roughness"])),
                      "spectral": _bounded_unit(float(m["spectral_distance"])),
                      "derivative": -float(m["derivative_corr"]),
                      "band": diagnostics["band_penalty"]}
        for key, value in diagnostics.items():
            trial.set_user_attr(key, value)
        trial.set_user_attr("objective_components", components)
        return float(sum(weights[k]*components[k] for k in DEFAULT))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=Path("estudo_rebeca/reviewer_experiments_causal_v3_gpu/filter_selection.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("estudo_rebeca/reviewer_filter_objective_weight_sensitivity"))
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    reference = pd.read_csv(args.reference).query("scenario == 'default'")
    assert len(reference) == 6
    plan = {"role": "training_only_filter_objective_weight_sensitivity",
            "scenarios": dict(scenarios()), "trial_budget": 24, "sampler_seed": 11,
            "families": ["gaussian", "whittaker"],
            "training_cutoff": "same per-asset training prefix as the published guardrail sensitivity",
            "weight_policy": "one coefficient changed at a time, without renormalising others; bands fixed",
            "reference": str(args.reference),
            "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            "forecasts_retrained": False, "external_targets_used": False}
    plan["sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    (args.output_dir/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    rows, inputs = [], []
    start = time.monotonic()
    for asset in reference.itertuples():
        series = load_asset_series(asset.source, int(asset.asset_rank), asset.asset, asset.ons_id)
        cutoff = int(asset.selection_end_index_exclusive)
        raw = series.values[:cutoff].copy()
        training = pd.Series((raw-raw.mean())/raw.std(), name="training_only")
        training_hash = hashlib.sha256(raw.tobytes()).hexdigest()
        inputs.append({"source": asset.source, "asset": asset.asset,
                       "ons_id": asset.ons_id, "training_observations": cutoff,
                       "last_training_timestamp": str(series.timestamps[cutoff-1]),
                       "training_values_sha256": training_hash})
        cache = {}
        baseline_filtered = None
        for scenario, weights in scenarios():
            study = search(training, weights, cache=cache)
            winner = study.best_trial
            d = winner.user_attrs
            filtered = _run_parametrized_filter(d["filter"], d["params"], training).to_numpy()
            if scenario == "default":
                baseline_filtered = filtered.copy()
                # Verify that the baseline reproduces the reported guardrail selection.
                if (d["filter"] != asset.name
                        or d["params"] != ast.literal_eval(asset.params)
                        or not np.isclose(winner.value, asset.objective_value)):
                    raise ValueError(f"default selection does not reproduce reference: {asset.asset}")
            row = {"source": asset.source, "asset_rank": asset.asset_rank,
                   "asset": asset.asset, "ons_id": asset.ons_id, "scenario": scenario,
                   "filter": d["filter"], "params": json.dumps(d["params"],sort_keys=True),
                   "objective": winner.value, "relative_mae": d["relative_mae"],
                   "roughness_ratio": d["roughness_ratio"],
                   "derivative_corr": d["metrics"]["derivative_corr"],
                   "band_penalty": d["band_penalty"],
                   "filtered_change_mae_training_sd": float(np.abs(filtered-baseline_filtered).mean()),
                   "training_observations": cutoff, "training_values_sha256": training_hash,
                   **{f"weight_{key}": value for key,value in weights.items()}}
            rows.append(row)
            trials = [{"number": t.number, "value": t.value, "suggestions": t.params,
                       "diagnostics": t.user_attrs} for t in study.trials]
            (args.output_dir/f"{asset.source}_r{asset.asset_rank}_{scenario}.json").write_text(
                json.dumps(trials,indent=2,default=float)+"\n")
            pd.DataFrame(rows).to_csv(args.output_dir/"selections.csv",index=False)
            print(f"[{len(rows)}/78] {asset.source} r{asset.asset_rank} {scenario}: "
                  f"{d['filter']} {d['params']} band={d['band_penalty']:.6g}",flush=True)
    pd.DataFrame(inputs).to_csv(args.output_dir/"training_manifest.csv",index=False)
    results = pd.DataFrame(rows)
    results["sigma"] = results.params.map(lambda p: json.loads(p)["sigma"])
    ranges = results.groupby(["source", "asset_rank", "asset"]).agg(
        selections=("scenario", "count"), sigma_min=("sigma", "min"),
        sigma_max=("sigma", "max"),
        max_filtered_change_training_sd=("filtered_change_mae_training_sd", "max"),
        min_derivative_corr=("derivative_corr", "min")).reset_index()
    ranges.to_csv(args.output_dir/"summary.csv",index=False)
    summary = {"completed_selections": len(rows), "assets": len(inputs),
               "scenario_count": len(list(scenarios())), "total_trials": len(rows)*24,
               "all_defaults_reproduced": True, "wall_seconds": time.monotonic()-start,
               "plan_sha256": plan["sha256"],
               "filter_counts": pd.DataFrame(rows)["filter"].value_counts().to_dict(),
               "nonzero_band_penalty_count": int(sum(r["band_penalty"]>0 for r in rows))}
    (args.output_dir/"report.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
