"""Verify every saved fit and summarize reduced-data transfer without selection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run1'
OUT = HERE / 'analysis'
ARMS = ['scratch', 'graph', 'correlation']
BLOCKS = [24, 72, 168]


def paired_interval(difference, block, draws=2000, seed=20261206):
    """Circular origin blocks shared across three paired seed resamples.

    Input [seed, origin] already averages the five leads at each origin, so
    every sampled origin retains its full multistep forecast. Prefix sums
    evaluate the sampled blocks without constructing repeated lead arrays.
    """
    difference = np.asarray(difference, dtype=float)
    nseeds, norigins = difference.shape
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, nseeds, size=(draws, nseeds))
    nfull, remainder = divmod(norigins, block)
    extended = np.concatenate([difference, difference[:, :block]], axis=1)
    prefix = np.pad(np.cumsum(extended, axis=1), ((0, 0), (1, 0)))
    offsets = np.arange(norigins)
    sums = prefix[:, offsets + block] - prefix[:, offsets]
    starts = rng.integers(0, norigins, size=(draws, nfull))
    total = sums[selected[:, :, None], starts[:, None, :]].sum(axis=2)
    if remainder:
        short = prefix[:, offsets + remainder] - prefix[:, offsets]
        last = rng.integers(0, norigins, size=draws)
        total += short[selected, last[:, None]]
    values = total.mean(axis=1) / norigins
    return np.quantile(values, [.025, .975])


def load_verified():
    manifest = json.loads((RUN / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    records = [json.loads(line) for line in (RUN / 'runs.jsonl').read_text().splitlines()]
    assert len(records) == manifest['expected_source_fits'] + manifest['expected_target_fits']
    source_rows = {(r['source'], r['seed']): r for r in records if r['phase'] == 'source'}
    assert len(source_rows) == manifest['expected_source_fits']
    targets = [r for r in records if r['phase'] == 'target']
    assert len(targets) == manifest['expected_target_fits']
    assert hashlib.sha256((HERE.parents[1] / 'time_series_dict.pkl').read_bytes()).hexdigest() == manifest['data_sha256']
    for index, (path, digest) in enumerate(manifest['source_sha256'].items()):
        snapshot = RUN / 'sources' / f'{index}_{Path(path).name}'
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == digest
    rows, losses, references, keys = [], {}, {}, set()
    for record in records:
        assert len(record['curve']) == 20
        assert np.isfinite([[r['train_mse'], r['selection_mse']] for r in record['curve']]).all()
        selected = min(record['curve'], key=lambda r: r['selection_mse'])
        assert selected['epoch'] == record['selected_epoch']
        assert selected['selection_mse'] == record['selection_mse']
        if record['phase'] != 'target':
            continue
        r = record
        key = r['budget'], r['target'], r['fraction'], r['arm'], r['seed']
        assert key not in keys
        keys.add(key)
        assert r['train_windows'] == int(4488 * r['fraction']) - 54
        assert r['updates'] == 20 * (9 if r['budget'] == 'updates' else int(np.ceil(r['train_windows'] / 512)))
        assert r['example_presentations'] == 20 * (4434 if r['budget'] == 'updates' else r['train_windows'])
        if r['source'] is not None:
            assert r['initial_hash'] == r['source_checkpoint_hash'] == source_rows[r['source'], r['seed']]['final_hash']
        with np.load(RUN / f"{r['prefix']}.npz") as saved:
            truth, prediction, origins = saved['targets'], saved['predictions'], saved['origins']
            assert truth.shape == prediction.shape == (1399, 5, 1)
            assert np.isfinite(prediction).all()
            np.testing.assert_array_equal(origins, np.arange(5611, 7010))
            if r['target'] not in references:
                references[r['target']] = truth.copy()
            np.testing.assert_array_equal(truth, references[r['target']])
            squared = (prediction.astype(float) - truth) ** 2
            loss = squared.mean(axis=(1, 2))
        losses[key] = loss
        row = {k: v for k, v in r.items() if k != 'curve'}
        row.update(mse=float(loss.mean()), rmse=float(np.sqrt(loss.mean())))
        row.update({f'mse_lead{i+1}': float(squared[:, i].mean()) for i in range(5)})
        rows.append(row)
    expected_keys = {(budget, c['target'], c['fraction'], arm, seed)
        for budget in manifest['budgets'] for c in manifest['conditions']
        for arm in ARMS for seed in manifest['seeds']}
    assert keys == expected_keys
    # Initial scratch weights and RNG seeds are paired across all fractions/budgets.
    for seed in manifest['seeds']:
        assert len({r['initial_hash'] for r in targets if r['seed'] == seed and r['arm'] == 'scratch'}) == 1
    return manifest, pd.DataFrame(rows), losses


def plot(frame, summary, budget, targets):
    colors = {'scratch': '#555555', 'graph': '#0072B2', 'correlation': '#D55E00'}
    labels = {'scratch': 'Scratch', 'graph': 'Graph transfer', 'correlation': 'Correlation transfer'}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True)
    fig.subplots_adjust(left=.085, right=.99, bottom=.18, top=.83, wspace=.28, hspace=.35)
    for ax, target in zip(axes.flat, targets):
        subset = summary[(summary.budget == budget) & (summary.target == target)]
        baseline = subset[(subset.arm == 'scratch') & (subset.fraction == 1.)].mse.iloc[0]
        for arm in ARMS:
            means = subset[subset.arm == arm].sort_values('fraction')
            ax.plot(100 * means.fraction, means.mse / baseline, '-o', markersize=4,
                    color=colors[arm], label=labels[arm], linewidth=1.5)
            replicates = frame[(frame.budget == budget) & (frame.target == target) & (frame.arm == arm)]
            ax.scatter(100 * replicates.fraction, replicates.mse / baseline,
                       color=colors[arm], s=13, alpha=.30, edgecolors='none')
        ax.axhline(1., color='black', linestyle='--', linewidth=.8)
        ax.set_title(target, fontsize=11)
        ax.set_yscale('log')
        ax.set_xticks([10, 25, 50, 75, 100])
        ax.grid(axis='y', alpha=.2)
        ax.spines[['right', 'top']].set_visible(False)
    fig.supxlabel('Target training history retained (%)', y=.095)
    fig.supylabel('Scoring MSE / full-data scratch mean (log scale)', x=.015)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(.5, .02),
               ncol=3, frameon=False)
    title = '20 target epochs' if budget == 'epochs' else '180 target updates; matched example presentations'
    fig.suptitle(title + '\nLines: three-seed means; faint points: individual seeds', fontsize=12, y=.98)
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'data_efficiency_{budget}.{extension}', dpi=200)
    plt.close(fig)


def reviewer_draft(matching, comparisons):
    table = matching[matching.arm == 'graph'].pivot(
        index='target', columns='budget', values='minimum_tested_matching_fraction')
    table = (100 * table).rename(columns={
        'epochs': 'History retained, 20 epochs (%)',
        'updates': 'History retained, 180 updates (%)'})
    text = [
        'Draft response to Reviewer 1, comment 7 (training-data requirement)', '',
        'We evaluated target-training-history fractions of 10%, 25%, 50%, 75%, and 100% '
        'for six reservoirs, using three paired seeds and the same proposed model for '
        'scratch, fixed graph-source transfer, and correlation-selected transfer. '
        'Each fraction retains a contiguous suffix ending at the original training cutoff; '
        'all input and target observations in a fitting window lie within that suffix. '
        'The selection and scoring intervals remain fixed at 1,119 and 1,399 windows. '
        'Correlation sources are selected using only the retained target interval, '
        'whereas graph sources remain prior designations. Source pretraining uses '
        'the full source history and a 20-epoch budget.', '',
        'With equal 20-epoch target budgets, graph transfer reaches or improves upon '
        'the mean scoring MSE of full-history scratch training with 50% history for '
        'Agua Vermelha, Barra Bonita, Funil, and Capivara, and with 75% for Jurumirim. '
        'Caconde requires 100% at the tested fractions. These are descriptive '
        'mean-error crossings, rather than formal equivalence or noninferiority results. '
        'Most corresponding paired 95% intervals include zero.', '',
        'At 50% history, graph transfer lowers mean MSE relative to scratch using '
        'the same history by 43.9-70.7% across the six targets under equal epochs. '
        'All three paired seeds improve for every target; paired seed/origin-block '
        'intervals exclude zero for block lengths 24, 72, and 168.', '',
        'Because fewer observations also imply fewer updates per epoch, we repeated '
        'the comparison with 180 target updates and 88,680 example presentations '
        'at every fraction. At 50% history, graph transfer lowers mean MSE versus '
        'same-history scratch by 1.3-45.6%. Paired intervals exclude zero across '
        'all three block lengths for Caconde, Funil, and Capivara; evidence is '
        'weaker for the other three targets. Scratch itself matches its full-history '
        'mean with reduced history on four targets in this sensitivity analysis. '
        'Thus part of the equal-epoch benefit reflects faster optimization, and '
        'the experiment does not support a universal reduction in data requirements.', '',
        'Minimum tested graph-transfer history matching the respective full-data '
        'scratch mean (each budget has its own full-data control):',
        table.to_string(), '',
        'The paired circular bootstrap uses 2,000 replicates, jointly resamples '
        'paired seeds and forecast-origin blocks, and retains all five leads per '
        'origin. Intervals are pointwise and exploratory, with three seeds and '
        'no multiplicity adjustment. At 50% history, every graph-minus-correlation '
        '95% interval at block length 72 includes zero in both budgets; these '
        'results do not establish superiority of graph source selection.', '',
        'The savings refer to target fitting history with pretrained sources available. '
        'The fixed target selection interval and source histories remain additional '
        'data requirements. Graph discovery was not repeated on reduced target history. '
        'The saved-array preprocessing limitations and previously examined scoring '
        'period also limit operational and out-of-dataset conclusions.', '',
        'This is a local draft; the Google Doc and manuscript have not been edited.',
    ]
    (OUT / 'reviewer_response_draft.txt').write_text('\n'.join(text) + '\n')


def main():
    OUT.mkdir(exist_ok=True)
    manifest, frame, losses = load_verified()
    frame.to_csv(OUT / 'runs.csv', index=False)
    summary = frame.groupby(['budget', 'group', 'target', 'fraction', 'arm'], as_index=False).agg(
        mse=('mse', 'mean'), mse_sd=('mse', 'std'), target_seconds=('seconds', 'mean'),
        train_windows=('train_windows', 'first'), updates=('updates', 'first'),
        example_presentations=('example_presentations', 'first'), source=('source', 'first'))
    summary.to_csv(OUT / 'summary.csv', index=False)
    comparisons = []
    targets = [t for _, _, names in manifest['groups'] for t in names]
    for budget in manifest['budgets']:
        for target in targets:
            for fraction in manifest['fractions']:
                pairs = [('graph', 'scratch', fraction), ('correlation', 'scratch', fraction),
                         ('graph', 'correlation', fraction), ('graph', 'scratch', 1.),
                         ('correlation', 'scratch', 1.)]
                for arm, reference, reference_fraction in pairs:
                    a = np.stack([losses[budget, target, fraction, arm, seed] for seed in manifest['seeds']])
                    b = np.stack([losses[budget, target, reference_fraction, reference, seed] for seed in manifest['seeds']])
                    for block in BLOCKS:
                        lower, upper = paired_interval(a - b, block)
                        comparisons.append(dict(budget=budget, target=target, fraction=fraction,
                            arm=arm, reference=reference, reference_fraction=reference_fraction,
                            block=block, mse=float(a.mean()), reference_mse=float(b.mean()),
                            delta_mse=float((a - b).mean()), ci_lower=lower, ci_upper=upper,
                            relative_reduction_pct=float(100 * (1 - a.mean() / b.mean())),
                            seed_wins=int((a.mean(1) < b.mean(1)).sum()), draws=2000))
    comparisons = pd.DataFrame(comparisons).drop_duplicates()
    comparisons.to_csv(OUT / 'paired_comparisons.csv', index=False)
    matching = []
    for budget in manifest['budgets']:
        for target in targets:
            subset = summary[(summary.budget == budget) & (summary.target == target)]
            baseline = subset[(subset.arm == 'scratch') & (subset.fraction == 1.)].mse.iloc[0]
            for arm in ARMS:
                matched = subset[(subset.arm == arm) & (subset.mse <= baseline)].sort_values('fraction')
                fraction = None if matched.empty else float(matched.iloc[0].fraction)
                matching.append(dict(budget=budget, target=target, arm=arm,
                    minimum_tested_matching_fraction=fraction,
                    target_training_history_reduction_pct=None if fraction is None else 100*(1-fraction),
                    full_scratch_mse=baseline,
                    matching_mse=None if fraction is None else float(matched.iloc[0].mse)))
    matching = pd.DataFrame(matching)
    matching.to_csv(OUT / 'descriptive_matching.csv', index=False)
    provenance = dict(
        manifest_sha256=hashlib.sha256((RUN / 'manifest.json').read_bytes()).hexdigest(),
        runs_sha256=hashlib.sha256((RUN / 'runs.jsonl').read_bytes()).hexdigest(),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_tests_sha256=hashlib.sha256((HERE / 'test_protocol.py').read_bytes()).hexdigest(),
        verified_target_fits=len(frame), verified_source_fits=manifest['expected_source_fits'],
        bootstrap_draws=2000, bootstrap_seed=20261206, block_lengths=BLOCKS,
    )
    (OUT / 'verification.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for budget in manifest['budgets']:
        plot(frame, summary, budget, targets)
    reviewer_draft(matching, comparisons)
    lines = [
        'Reduced target-training-history experiment', '',
        f"Verified {len(frame)} target fits and {manifest['expected_source_fits']} source fits.",
        'Fractions: 10%, 25%, 50%, 75%, 100%; three paired seeds per condition.',
        'Training observations: 448, 1122, 2244, 3366, 4488.',
        'Training windows (all inputs and five-step targets inside suffix): 394, 1068, 2190, 3312, 4434.',
        'Selection/scoring: fixed 1119/1399 windows; target timestamp partitions disjoint.',
        'Primary: 20 epochs. Sensitivity: 180 updates and 88680 example presentations at every fraction.',
        '', 'Minimum tested fractions matching the full-data scratch MEAN scoring MSE:',
        matching.to_string(index=False), '',
        'These are descriptive crossings, not formal equivalence/noninferiority findings.',
        'Scratch crossings are reported too: a reduced-data transfer crossing alone does not establish a transfer-specific advantage.',
        'See reviewer_response_draft.txt for the main findings and their interpretation.',
        'Inspect paired_comparisons.csv for paired seed/origin-block 95% intervals at blocks 24/72/168.',
        'Intervals are pointwise and exploratory, with only three seeds and no multiplicity adjustment.',
        '', 'Scope and limitations:',
        '- Target fitting history only is reduced. Selection history remains fixed and additional.',
        '- Graph sources are fixed prior designations; graph discovery was not repeated with less target history.',
        '- Correlation sources use only the retained target interval; their identities can change by fraction.',
        '- Sources have full histories and 20-epoch pretraining; source cost is additional.',
        '- Saved-array preprocessing and graph fitting provenance remain unverified.',
        '- The scoring period was examined in previous experiments; this is within-dataset supporting evidence.',
        '- Fractions change seasonal/regime coverage as well as sample count; suffixes share a fixed cutoff.',
        '- All sources and 100% controls were retrained using the code snapshot saved with this experiment.',
        '', 'No manuscript or Google Doc edits were made.',
    ]
    (OUT / 'report.txt').write_text('\n'.join(lines) + '\n')
    print(matching.to_string(index=False))


if __name__ == '__main__':
    main()
