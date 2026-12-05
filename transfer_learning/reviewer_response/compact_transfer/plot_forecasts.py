"""Reproduce transfer forecasting figures from immutable saved predictions.

Run from any directory: python reviewer_response/compact_transfer/plot_forecasts.py
No training or checkpoint selection is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run1'
OUT = HERE / 'forecast_figures'
ARMS = ('scratch', 'graph', 'correlation')
LABELS = ('Scratch', 'Graph transfer', 'Correlation transfer')
COLORS = ('#0072B2', '#D55E00', '#009E73')
STYLES = ('--', '-', ':')
NAMES = {'A. VERMELHA': 'Água Vermelha', 'B. BONITA': 'Barra Bonita',
         'CACONDE': 'Caconde', 'S.DO FACÃO': 'Salto do Facão'}


def load_record(record, hashes):
    path = RUN / (record['prefix'] + '.npz')
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        truth, pred, origins = (data[k].copy() for k in ('targets', 'predictions', 'origins'))
    if truth.shape != pred.shape or truth.shape != (1399, 5, 1):
        raise ValueError(f'Unexpected forecast shape: {path}')
    np.testing.assert_array_equal(origins, np.arange(5611, 7010))
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError(f'Nonfinite forecast: {path}')
    # Overlapping observations must agree at their actual observation indices.
    np.testing.assert_array_equal(truth[:-1, 1:, :], truth[1:, :-1, :])
    return truth[:, :, 0], pred[:, :, 0], origins


def save(fig, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=220)
    plt.close(fig)


def decorate(ax):
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylabel('Level (saved-array scale)')


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((RUN / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Transfer experiment is incomplete')
    records = [json.loads(line) for line in (RUN / 'runs.jsonl').read_text().splitlines()]
    if len(records) != 39:
        raise ValueError('Expected all 39 fits')
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11,
                         'axes.titlesize': 12, 'pdf.fonttype': 42})
    hashes, metrics, exports = {}, [], []
    loaded = {}
    for record in records:
        truth, pred, origins = load_record(record, hashes)
        loaded[record['prefix']] = (truth, pred, origins)
        for lead in range(5):
            metrics.append(dict(prefix=record['prefix'], phase=record['phase'],
                target=record['target'], source=record['source'], arm=record['arm'],
                seed=record['seed'], lead=lead+1,
                mse=float(np.mean((pred[:, lead]-truth[:, lead])**2)),
                mae=float(np.mean(abs(pred[:, lead]-truth[:, lead])))))
    # First declared seed, never chosen by scoring error; retain all other seeds too.
    for seed in manifest['seeds']:
        fig, axes = plt.subplots(3, 2, figsize=(13, 9), layout='constrained')
        for row, target in enumerate(manifest['targets']):
            selected = [next(r for r in records if r['phase']=='target' and
                        r['target']==target and r['seed']==seed and r['arm']==arm)
                        for arm in ARMS]
            reference, _, origins = loaded[selected[0]['prefix']]
            # Fixed fifth lead: each plotted value is issued five observations ahead.
            x = origins + 4
            for col, count in enumerate((len(x), 168)):
                ax = axes[row, col]
                ax.plot(x[:count], reference[:count, 4], color='#222222',
                        lw=1.7, label='Observed', zorder=4)
                for record, label, color, style in zip(selected, LABELS, COLORS, STYLES):
                    truth, pred, other_origins = loaded[record['prefix']]
                    np.testing.assert_array_equal(truth, reference)
                    np.testing.assert_array_equal(other_origins, origins)
                    ax.plot(x[:count], pred[:count, 4], color=color, ls=style,
                            lw=1.3, alpha=.9, label=label)
                detail = 'Full scoring interval' if col==0 else 'First 168 scoring origins'
                ax.set_title(f'{NAMES[target]} — {detail}')
                decorate(ax)
                ax.set_xlabel('Observation index')
            for i, observation in enumerate(x):
                exports.append(dict(target=target, seed=seed, origin=int(origins[i]),
                    observation=int(observation), lead=5, observed=float(reference[i,4]),
                    **{arm:float(loaded[r['prefix']][1][i,4]) for arm,r in zip(ARMS,selected)}))
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncols=4, frameon=False)
        save(fig, f'target_forecasts_seed{seed}')
    # Source forecasts document the pretraining stage separately from target fine tuning.
    seed = manifest['seeds'][0]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), layout='constrained')
    for ax, source in zip(axes, manifest['sources']):
        record = next(r for r in records if r['phase']=='source' and r['source']==source and r['seed']==seed)
        truth, pred, origins = loaded[record['prefix']]
        ax.plot(origins+4, truth[:,4], color='#222222', lw=1.5, label='Observed')
        ax.plot(origins+4, pred[:,4], color='#D55E00', ls='--', lw=1.2, label='Pretrained source')
        ax.set_title(NAMES.get(source, source.title()))
        decorate(ax)
        ax.set_xlabel('Observation index')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, frameon=False)
    save(fig, f'source_forecasts_seed{seed}')
    for name, rows in [('lead_metrics.csv', metrics), ('target_fifth_lead.csv', exports)]:
        with (OUT/name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    provenance = dict(seed_policy='All paired seeds; first declared seed in manuscript',
        lead=5, alignment='observation = saved origin + lead - 1',
        detail_policy='First 168 scoring origins, fixed for every target and arm',
        aggregation='None: no averaging across overlapping horizons or seeds',
        scale=manifest['scale'], inputs_sha256=hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (OUT/'README.txt').write_text(
        'Forecasting curves for the completed compact transfer experiment.\n'
        'Each point is a fifth-lead forecast aligned to its target observation.\n'
        'These are rolling forecasts using observed history, not one long recursive forecast.\n'
        'All three seeds are provided; manuscript uses first declared seed 30100.\n'
        'Zoom uses the first 168 scoring origins without inspecting errors.\n'
        'Source panels show pretraining; target panels compare all three initialization arms.\n'
        'Scale is the saved-array scale; timestamps and physical units are unverified.\n'
        'lead_metrics.csv preserves all five leads for all 39 fits.\n'
        'Regenerate: python reviewer_response/compact_transfer/plot_forecasts.py\n')
    print(f'Generated forecast figures and verified all {len(records)} prediction archives in {OUT}')


if __name__ == '__main__':
    main()
