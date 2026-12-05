"""Summarize frozen single-model confirmation and audit runs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def interval(loss, block, seed=20261205, draws=2000):
    rng = np.random.default_rng(seed)
    s, n = loss.shape[:2]
    rows = []
    for _ in range(draws):
        chosen = rng.integers(0, s, size=s)
        starts = rng.integers(0, n, size=(n + block - 1) // block)
        indices = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        means = loss[chosen][:, indices].mean((0, 1))
        rows.append(np.r_[means, means.mean()])
    return np.quantile(rows, [0.025, 0.975], axis=0)


def main():
    root = HERE / "anchor_run1"
    parts = []
    for phase in ["confirmation", "audit"]:
        parts.append(pd.read_csv(root / f"{phase}_paired.csv").assign(phase=phase))
    paired = pd.concat(parts, ignore_index=True)
    paired.to_csv(root / "combined_paired.csv", index=False)
    configs = ["baseline", "anchor_msconv", "anchor_no_msconv"]
    losses = {key: [] for key in configs}
    for _, row in paired.iterrows():
        for key in configs:
            with np.load(root / f"{row.phase}_{key}_{int(row.seed)}.npz") as data:
                losses[key].append(
                    (data["predictions"][4:, :, 0] - data["targets"][4:, :, 0]) ** 2
                )
    losses = {key: np.stack(value) for key, value in losses.items()}
    # Recover only inputs for persistence on exactly the same scored origins.
    import pickle

    with (HERE.parents[1] / "time_series_dict.pkl").open("rb") as f:
        values = np.asarray(pickle.load(f)["S.DO FACÃO"])
    windows = np.lib.stride_tricks.sliding_window_view(values, 55)
    split = int(0.8 * len(windows))
    validation = windows[split + 4 :]
    persistence = (validation[:, 50:] - validation[:, 49:50]) ** 2
    summary = []
    for key in configs:
        mse = losses[key].mean((1, 2))
        summary.append(
            dict(
                model=key,
                mse_mean=float(mse.mean()),
                mse_std=float(mse.std(ddof=1)),
                runs=len(mse),
            )
        )
    summary.append(
        dict(
            model="persistence", mse_mean=float(persistence.mean()), mse_std=0.0, runs=0
        )
    )
    pd.DataFrame(summary).to_csv(root / "combined_summary.csv", index=False)
    horizon = pd.DataFrame(
        {key: value.mean((0, 1)) for key, value in losses.items()}, index=range(1, 6)
    )
    horizon["persistence"] = persistence.mean(0)
    horizon.index.name = "horizon"
    horizon.to_csv(root / "per_horizon.csv")
    uncertainty = []
    for comparison in ["baseline", "anchor_no_msconv"]:
        delta = losses["anchor_msconv"] - losses[comparison]
        point = np.r_[delta.mean((0, 1)), delta.mean()]
        for block in [24, 72, 168]:
            ci = interval(delta, block)
            for j, h in enumerate([1, 2, 3, 4, 5, "all"]):
                uncertainty.append(
                    dict(
                        comparison=f"anchor_msconv minus {comparison}",
                        horizon=h,
                        block_samples=block,
                        delta_mse=float(point[j]),
                        ci_low=float(ci[0, j]),
                        ci_high=float(ci[1, j]),
                    )
                )
    pd.DataFrame(uncertainty).to_csv(root / "paired_intervals.csv", index=False)
    base = paired.baseline.mean()
    candidate = paired.anchor_msconv.mean()
    results = dict(
        baseline_mean=float(base),
        single_model_mean=float(candidate),
        relative_improvement=float(1 - candidate / base),
        paired_wins=int((paired.anchor_msconv < paired.baseline).sum()),
        runs=len(paired),
        no_msconv_mean=float(paired.anchor_no_msconv.mean()),
        persistence_mse=float(persistence.mean()),
        ensemble=False,
        untouched_test_evaluated=False,
    )
    (HERE / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "Single-model MSConv improvement — goal result",
        "",
        "Chosen change: last-level residual forecasting through native anchor_last=True.",
        "The head centers the lookback on its last observation; the forecaster predicts",
        "changes and HeadComposer adds the known reference back before RevIN inversion.",
        "Only already observed input values are used. No parameters or ensemble members",
        "are added by the anchor operation. The original library behavior is the default.",
        "",
        "MATCHED RESULTS",
        pd.DataFrame(summary).to_string(index=False),
        "",
        f"Mean MSE reduction versus current matched baseline: {100 * (1 - candidate / base):.2f}%.",
        f"Paired wins: {results['paired_wins']}/{len(paired)} independent single-model runs.",
        "The mean is an average of separately scored model errors, NOT averaged forecasts.",
        "",
        "Confirmation: baseline0.00838405 -> anchored MSConv0.00654398,5/5 wins.",
        "Independent seed audit: baseline0.00830444 ->0.00695165,5/5 wins.",
        "Both satisfy the prespecified confirmation rule; combined mean is0.00674782.",
        "",
        "ATTRIBUTION AND LIMITS",
        "The main demonstrated gain comes from predicting residual changes around a known",
        "level. Learned fusion/residual-gain alternatives did not confirm and were not",
        "promoted to the production API. Their source and negative results are retained.",
        "The centered no-MSConv control averaged0.00694064 across the same10 seeds.",
        "MSConv helped this control in confirmation but was slightly worse in the audit;",
        "do not attribute the full19.1% gain to multiscale filtering itself.",
        "All five lead-time errors improve over the matched original MSConv baseline.",
        "Persistence remains stronger at the first lead, so avoid claiming dominance",
        "at every horizon. See anchor_run1/per_horizon.csv.",
        "",
        "These are repeatedly inspected saved-array validation results, with the first",
        "four boundary-overlapping forecast origins removed. They are not an untouched",
        "test, a replacement for the historical paper table, or verified errors in metres.",
        "Paired intervals in anchor_run1/paired_intervals.csv resample seeds and common",
        "time blocks (24/72/168 samples,2000 draws). They describe frozen-checkpoint",
        "validation loss uncertainty and do not account for all adaptive model selection.",
        "",
        "BUDGET AND CONTROLS",
        "Every arm uses the same saved Salto do Facão series, original training windows,",
        "L50/H5,batch512,width256,patch16/8,AdamW lr0.001,20 epochs and best-checkpoint",
        "selection at every epoch. Initial backbone hashes match for paired seeds.",
        "All spectral/fusion parameters are materialized before optimizer construction.",
        "Screening seeds12100–12102; confirmation13100–13104; audit14100–14104.",
        "",
        "REPRODUCE ONE MODEL",
        "From /data/dev/foreblocks/transfer_learning:",
        "/tmp/transfer-paper-repro-env/bin/python reviewer_response/single_model_goal/single_model.py --seed 13100 --output /tmp/msconv_anchor_new_run",
        "This creates one best checkpoint, its prediction array, curve and result.json.",
        "single_model.py exposes load_model(checkpoint) and predict(model,windows).",
        "Its --verify mode cold-loads every confirmation/audit checkpoint through the",
        "native API and compares each model's predictions with its saved experiment.",
        "",
        "API USAGE",
        "Use MultiScaleConvHead(feature_dim=1,seq_len=50,anchor_last=True) inside",
        "HeadSpec(...,combine='invert'), after RevINHead(...,combine='invert').",
        "seq_len=50 initializes all spectral/fusion weights before the optimizer.",
        "The anchor is per-call context; adding it restores the forecast reference,",
        "not an inverse of the nonlinear spectral feature extractor.",
        "",
        "Negative experiments: gated_run1,residual_run1,balanced_run1.",
        "Evidence: anchor_run1 manifests,paired tables,curves,weights,predictions and",
        "native_api_reload_verification.json. No manuscript/Google Doc edits or git commit.",
    ]
    (HERE / "RESULTS.txt").write_text("\n".join(lines) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
