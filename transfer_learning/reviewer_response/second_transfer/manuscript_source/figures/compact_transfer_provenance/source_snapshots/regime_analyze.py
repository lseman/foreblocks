"""Regime analysis with paired seed and within-fold origin-block uncertainty."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import study

HERE = Path(__file__).resolve().parent
OUT = HERE / "analysis"
REGIMES = ["all", "high_persistence_error", "other_persistence_error",
           "high_volatility", "other_volatility", "high_trend", "other_trend",
           "high_last_jump", "other_last_jump"]
LEADS = ["all", "1", "2", "3", "4", "5", "2-5"]


def lead_metrics(values):
    return np.concatenate([values.mean(-1, keepdims=True), values,
                           values[..., 1:].mean(-1, keepdims=True)], axis=-1)


def episode_count(mask):
    return int(np.sum(mask & ~np.r_[False, mask[:-1]]))


def block_bootstrap(a, b, masks, block, draws=2000, seed=20261205):
    """Pair arms/seeds; independently resample contiguous origins within folds.

    a/b: [fold,seed,origin,lead-group] loss arrays. masks: [fold,origin,regime].
    Regimes are carried with their sampled origins; empty draws remain missing.
    """
    assert a.shape == b.shape and masks.shape[:2] == (a.shape[0], a.shape[2])
    folds, seeds, origins, channels = a.shape
    rng = np.random.default_rng(seed)
    flat_masks = masks.reshape(-1, masks.shape[-1]).astype(float)
    differences, reductions = [], []
    for start in range(0, draws, 100):
        batch = min(100, draws-start)
        selected = rng.integers(0, seeds, size=(batch, seeds))
        seed_weights = np.zeros((batch, seeds))
        np.add.at(seed_weights, (np.arange(batch)[:, None], selected), 1/seeds)
        time_weights = np.zeros((batch, folds, origins))
        for fold in range(folds):
            starts = rng.integers(0, origins, size=(batch, (origins+block-1)//block))
            indices = ((starts[..., None]+np.arange(block)) % origins).reshape(batch, -1)[:, :origins]
            np.add.at(time_weights[:, fold], (np.arange(batch)[:, None], indices), 1)
        denominator = time_weights.reshape(batch, -1) @ flat_masks
        boot_means = []
        for loss in (a, b):
            selected_loss = np.einsum('bs,fsnc->bfnc', seed_weights, loss, optimize=True)
            weighted = np.einsum('bfnc,bfn->bcfn', selected_loss, time_weights)
            numerator = weighted.reshape(batch*channels, -1) @ flat_masks
            numerator = numerator.reshape(batch, channels, -1)
            with np.errstate(invalid='ignore', divide='ignore'):
                boot_means.append(numerator/denominator[:, None, :])
        differences.append(boot_means[0]-boot_means[1])
        with np.errstate(invalid='ignore', divide='ignore'):
            reductions.append(100*(1-boot_means[0]/boot_means[1]))
    return np.concatenate(differences), np.concatenate(reductions)


def original_dataset():
    source = HERE.parent/'single_model_goal/anchor_run1'
    rows = pd.read_csv(source/'combined_paired.csv')
    arrays = {"msconv": [], "no_msconv": []}
    for row in rows.itertuples():
        for arm, key in [('msconv','anchor_msconv'),('no_msconv','anchor_no_msconv')]:
            with np.load(source/f'{row.phase}_{key}_{row.seed}.npz') as saved:
                arrays[arm].append(saved['predictions'][4:, :, 0].astype(float)-saved['targets'][4:, :, 0])
    arrays = {arm: np.stack(v)[None] for arm, v in arrays.items()}
    x, y = study.make_windows(study.source_values())
    end = int(.8*len(x))
    score = np.arange(end+4, len(x))
    masks, thresholds, _ = study.regimes(x, y, np.arange(end))
    mask_array = np.stack([masks[key][score] for key in REGIMES], axis=-1)[None]
    persistence = y[score].astype(float)-x[score, -1:, ...]
    return arrays, mask_array, ["original"], persistence[None], {"original": thresholds}


def rolling_dataset():
    run = study.OUT
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    rows = [json.loads(line) for line in (run/'runs.jsonl').read_text().splitlines()]
    assert len(rows) == 90
    arrays = {arm: [] for arm in study.ARMS}
    mask_array, persistence = [], []
    x, y = study.make_windows(study.source_values())
    thresholds = {}
    score_sets = []
    for fold in range(1, 4):
        with np.load(run/f'fold{fold}_indices_regimes.npz') as saved:
            score = saved['score'].copy()
            train, dev = saved['train'], saved['dev']
            assert train[-1]+54 < dev[0]+50 and dev[-1]+54 < score[0]+50
            mask_array.append(np.stack([saved[f'mask_{key}'][score] for key in REGIMES], axis=-1))
        score_sets.append(set(score.tolist()))
        persistence.append(y[score].astype(float)-x[score, -1:])
        for seed in study.SEEDS:
            hashes = {r['backbone_initial_sha256'] for r in rows if r['fold']==fold and r['seed']==seed}
            assert len(hashes) == 1
        for arm in study.ARMS:
            values = []
            for seed in study.SEEDS:
                with np.load(run/f'fold{fold}_{arm}_{seed}.npz') as saved:
                    np.testing.assert_array_equal(saved['scoring_origins'], score)
                    np.testing.assert_array_equal(saved['targets'][..., 0], y[score])
                    assert np.isfinite(saved['predictions']).all()
                    values.append(saved['predictions'][..., 0].astype(float)-saved['targets'][..., 0])
            arrays[arm].append(np.stack(values))
        thresholds[f'fold{fold}'] = manifest['folds'][fold-1]['thresholds']
    assert all(not score_sets[a] & score_sets[b] for a in range(3) for b in range(a+1, 3))
    return ({arm: np.stack(v) for arm, v in arrays.items()}, np.stack(mask_array),
            ['fold1','fold2','fold3'], np.stack(persistence), thresholds)


def summarize(name, data):
    arrays, masks, fold_names, persistence, thresholds = data
    mean_rows, count_rows, intervals, seed_rows = [], [], [], []
    sq = {arm: lead_metrics(error**2) for arm, error in arrays.items()}
    absolute = {arm: lead_metrics(np.abs(error)) for arm, error in arrays.items()}
    persist_sq = lead_metrics(persistence**2)
    for r, regime in enumerate(REGIMES):
        for f, fold in enumerate(fold_names):
            count_rows.append(dict(dataset=name, fold=fold, regime=regime,
                                   origins=int(masks[f, :, r].sum()),
                                   episodes=episode_count(masks[f, :, r]),
                                   total_origins=masks.shape[1],
                                   threshold=None if regime=='all' else thresholds[fold][regime.split('_',1)[1]]))
        mask = masks[..., r]
        denominator = mask.sum()
        for c, lead in enumerate(LEADS):
            for arm in arrays:
                pooled_mse = (sq[arm][..., c]*mask[:, None]).sum()/denominator/sq[arm].shape[1]
                pooled_mae = (absolute[arm][..., c]*mask[:, None]).sum()/denominator/sq[arm].shape[1]
                mean_rows.append(dict(dataset=name, fold='pooled', regime=regime, lead=lead,
                                      arm=arm, mse=float(pooled_mse), mae=float(pooled_mae), origins=int(denominator)))
                for f, fold in enumerate(fold_names):
                    subset = mask[f]
                    mean_rows.append(dict(dataset=name, fold=fold, regime=regime, lead=lead,
                        arm=arm, mse=float(sq[arm][f, :, subset, c].mean()) if subset.any() else np.nan,
                        mae=float(absolute[arm][f, :, subset, c].mean()) if subset.any() else np.nan,
                        origins=int(subset.sum())))
            mean_rows.append(dict(dataset=name, fold='pooled', regime=regime, lead=lead,
                arm='persistence', mse=float((persist_sq[..., c]*mask).sum()/denominator),
                mae=float((lead_metrics(np.abs(persistence))[..., c]*mask).sum()/denominator),
                origins=int(denominator)))
        for control in arrays:
            if control == 'msconv':
                continue
            seed_a = (sq['msconv'][..., 0]*mask[:, None]).sum((0, 2))/denominator
            seed_b = (sq[control][..., 0]*mask[:, None]).sum((0, 2))/denominator
            for i, (a, b) in enumerate(zip(seed_a, seed_b)):
                seed_rows.append(dict(dataset=name, regime=regime, comparison=control,
                                      seed_index=i, msconv_mse=float(a), control_mse=float(b),
                                      delta_mse=float(a-b), relative_reduction_pct=float(100*(1-a/b))))
    for control in arrays:
        if control == 'msconv':
            continue
        for block in (24, 72, 168):
            differences, reductions = block_bootstrap(sq['msconv'], sq[control], masks, block)
            for r, regime in enumerate(REGIMES):
                for c, lead in enumerate(LEADS):
                    for confidence in (.95, .975):
                        alpha = (1-confidence)/2
                        low, high = np.nanquantile(differences[:, c, r], [alpha, 1-alpha])
                        rl, rh = np.nanquantile(reductions[:, c, r], [alpha, 1-alpha])
                        intervals.append(dict(dataset=name, comparison=control, regime=regime,
                            lead=lead, block=block, confidence=confidence,
                            ci_low=float(low), ci_high=float(high),
                            reduction_ci_low_pct=float(rl), reduction_ci_high_pct=float(rh),
                            valid_draws=int(np.isfinite(differences[:, c, r]).sum()), draws=len(differences)))
    return mean_rows, count_rows, intervals, seed_rows


def main():
    OUT.mkdir(exist_ok=True)
    accumulated = [[], [], [], []]
    for name, dataset in [('original_validation', original_dataset()), ('rolling', rolling_dataset())]:
        print('Analyzing', name, flush=True)
        for target, values in zip(accumulated, summarize(name, dataset)):
            target.extend(values)
    frames = [pd.DataFrame(v) for v in accumulated]
    for name, frame in zip(['metrics','regime_counts','intervals','paired_seeds'], frames):
        frame.to_csv(OUT/f'{name}.csv', index=False)
    metrics, _, intervals, paired = frames
    decisions = {}
    for regime in ['all','high_persistence_error']:
        ci = intervals[(intervals.dataset=='rolling') & (intervals.comparison=='no_msconv')
                       & (intervals.regime==regime) & (intervals.lead=='all')]
        subset = metrics[(metrics.dataset=='rolling') & (metrics.regime==regime) & (metrics.lead=='all')]
        pivot = subset.pivot(index='fold', columns='arm', values='mse')
        folds_improved = int((pivot.loc[['fold1','fold2','fold3'],'msconv']
                              < pivot.loc[['fold1','fold2','fold3'],'no_msconv']).sum())
        matched = paired[(paired.dataset=='rolling') & (paired.regime==regime) & (paired.comparison=='no_msconv')]
        decisions[regime] = dict(msconv_mse=float(pivot.loc['pooled','msconv']),
            no_msconv_mse=float(pivot.loc['pooled','no_msconv']),
            relative_mse_reduction_pct=float(100*(1-pivot.loc['pooled','msconv']/pivot.loc['pooled','no_msconv'])),
            folds_improved=folds_improved, paired_seed_wins=int((matched.delta_mse<0).sum()),
            all_block_95_intervals_below_zero=bool((ci[ci.confidence==.95].ci_high<0).all()),
            all_block_975_intervals_below_zero=bool((ci[ci.confidence==.975].ci_high<0).all()),
            reporting_gate_passed=bool((ci.ci_high<0).all() and folds_improved>=2))
    (OUT/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    print(json.dumps(decisions,indent=2))


if __name__ == '__main__':
    main()
