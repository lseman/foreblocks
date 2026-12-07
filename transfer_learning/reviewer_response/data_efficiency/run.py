"""Fixed reduced-history transfer experiment; run with the existing CUDA env."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'reviewer_response/compact_transfer'))
import run as engine

np, torch, api, native = engine.np, engine.torch, engine.api, engine.native
FRACTIONS = [.1, .25, .5, .75, 1.]
GROUPS = [
    ('facao', 'S.DO FACÃO', ['A. VERMELHA', 'B. BONITA', 'CACONDE']),
    ('manso', 'MANSO', ['JURUMIRIM', 'FUNIL', 'CAPIVARA']),
]
OUT = HERE / 'run1'


def reduced_parts(values, fraction):
    if not 0 < fraction <= 1:
        raise ValueError('fraction must lie in (0, 1]')
    parts = engine.split(values)
    end = int(.64 * len(values))
    start = end - math.floor(end * fraction)
    x, y, origins = parts['train']
    mask = origins - 50 >= start
    if not mask.any():
        raise ValueError('History must contain at least 55 observations')
    parts['train'] = x[mask], y[mask], origins[mask]
    return parts, start, end


def correlation_choices(data, targets, start, end):
    candidates = sorted(k for k, v in data.items() if k not in targets
                        and len(v) == 7014 and np.isfinite(v).all()
                        and np.std(v[start:end]) > 0)
    choices, rankings = {}, {}
    for target in targets:
        if np.std(data[target][start:end]) == 0:
            raise ValueError(f'Constant target interval: {target}')
        rows = [dict(source=k, absolute_correlation=abs(float(np.corrcoef(
            np.asarray(data[target])[start:end], np.asarray(data[k])[start:end])[0, 1])))
            for k in candidates]
        rows.sort(key=lambda r: (-r['absolute_correlation'], r['source']))
        if not rows:
            raise ValueError('No eligible source')
        choices[target], rankings[target] = rows[0]['source'], rows
    return choices, rankings


class MatchedBatches:
    """Cycle shuffled subsets while matching full-data batch sizes per check."""
    def __init__(self, size, reference_size=4434, batch_size=512):
        self.size = size
        self.batch_sizes = [min(batch_size, reference_size - i)
                            for i in range(0, reference_size, batch_size)]

    def __len__(self):
        return len(self.batch_sizes)

    def __iter__(self):
        pending = []
        for size in self.batch_sizes:
            while len(pending) < size:
                pending.extend(torch.randperm(self.size).tolist())
            yield pending[:size]
            pending = pending[size:]


def fit(model, parts, seed, prefix, metadata, budget='epochs', save_weights=False):
    initial_hash = engine.state_hash(engine.snapshot(model))
    dataset = api.TensorDataset(*parts['train'][:2])
    if budget == 'updates':
        loader = api.DataLoader(dataset, batch_sampler=MatchedBatches(len(dataset)))
    elif budget == 'epochs':
        loader = api.DataLoader(dataset, batch_size=512, shuffle=True)
    else:
        raise ValueError(budget)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    trainer = api.Trainer(model=model, optimizer=optimizer, auto_track=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.synchronize()
    callback = engine.Best(*parts['selection'][:2])
    trainer.train(loader, epochs=20, callbacks=[callback])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - callback.started
    model.load_state_dict(callback.state, strict=True)
    predictions = native.predict(model, parts['scoring'][0])
    if not np.isfinite(predictions).all():
        raise ValueError('Nonfinite scoring predictions')
    np.savez_compressed(OUT / f'{prefix}.npz', predictions=predictions,
                        targets=parts['scoring'][1].numpy(), origins=parts['scoring'][2])
    if save_weights:
        torch.save(callback.state, OUT / f'{prefix}.pt')
    row = dict(**metadata, prefix=prefix, budget=budget, initial_hash=initial_hash,
               final_hash=engine.state_hash(callback.state), seconds=seconds,
               selection_mse=callback.best,
               selected_epoch=min(callback.rows, key=lambda r: r['selection_mse'])['epoch'],
               train_windows=len(dataset), updates=20 * len(loader),
               example_presentations=20 * (4434 if budget == 'updates' else len(dataset)),
               curve=callback.rows)
    with (OUT / 'runs.jsonl').open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(prefix, 'selection', callback.best, 'seconds', round(seconds, 2), flush=True)
    return row


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required in the existing local environment')
    with (ROOT / 'time_series_dict.pkl').open('rb') as stream:
        data = pickle.load(stream)
    conditions, rankings = [], {}
    for group, graph, targets in GROUPS:
        for fraction in FRACTIONS:
            _, start, end = reduced_parts(data[targets[0]], fraction)
            choices, ranking = correlation_choices(data, targets, start, end)
            rankings[f'{group}_{fraction}'] = ranking
            for target in targets:
                conditions.append(dict(group=group, graph=graph, target=target,
                    fraction=fraction, start=start, end=end, correlation=choices[target]))
    sources = sorted({c[k] for c in conditions for k in ['graph', 'correlation']})
    files = [Path(__file__), HERE / 'protocol.txt', Path(engine.__file__),
             Path(native.__file__), Path(api.__file__),
             ROOT.parent / 'src/foreblocks/nn/heads/blocks/multiscale_conv_head.py',
             ROOT.parent / 'src/foreblocks/models/forecasting.py',
             ROOT.parent / 'src/foreblocks/nn/transformer/runtime/decoding.py',
             ROOT.parent / 'src/foreblocks/nn/attention/preparation/masking.py']
    (OUT / 'sources').mkdir()
    hashes = {}
    for i, path in enumerate(files):
        content = path.read_bytes()
        (OUT / 'sources' / f'{i}_{path.name}').write_bytes(content)
        hashes[str(path)] = hashlib.sha256(content).hexdigest()
    manifest = dict(status='running', created=datetime.now(timezone.utc).isoformat(),
        fractions=FRACTIONS, groups=GROUPS, seeds=engine.SEEDS, conditions=conditions,
        sources=sources, budgets=['epochs', 'updates'], expected_target_fits=540,
        expected_source_fits=3 * len(sources), source_sha256=hashes,
        data_sha256=hashlib.sha256((ROOT / 'time_series_dict.pkl').read_bytes()).hexdigest(),
        library=api.foreblocks.__file__, torch_version=torch.__version__,
        device=torch.cuda.get_device_name(), preprocessing_provenance_verified=False,
        graph_fitting_interval_verified=False, fixed_selection_windows=1119,
        fixed_scoring_windows=1399, source_epochs=20, target_selection_checks=20)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    (OUT / 'correlation_rankings.json').write_text(json.dumps(rankings, indent=2, ensure_ascii=False) + '\n')
    for seed in engine.SEEDS:
        source_rows = {}
        for i, source in enumerate(sources):
            model = native.build_model(seed)
            source_rows[source] = fit(model, engine.split(data[source]), seed + 200_000,
                f'source{i}_{seed}', dict(phase='source', source=source, seed=seed), save_weights=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        for index, condition in enumerate(conditions):
            parts, start, end = reduced_parts(data[condition['target']], condition['fraction'])
            for budget in ['epochs', 'updates']:
                for arm, source in [('scratch', None), ('graph', condition['graph']),
                                    ('correlation', condition['correlation'])]:
                    model = native.build_model(seed)
                    source_hash = None
                    if source is not None:
                        source_row = source_rows[source]
                        state = torch.load(OUT / f"{source_row['prefix']}.pt", map_location='cpu', weights_only=True)
                        source_hash = engine.state_hash(state)
                        assert source_hash == source_row['final_hash']
                        model.load_state_dict(state, strict=True)
                        del state
                    row = fit(model, parts, seed + 300_000,
                        f'target{index}_{budget}_{arm}_{seed}',
                        dict(**condition, phase='target', arm=arm, source=source, seed=seed,
                             source_checkpoint_hash=source_hash,
                             source_training_seconds=0. if source is None else source_rows[source]['seconds']),
                        budget=budget)
                    if source is not None:
                        assert row['initial_hash'] == source_hash
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
    # Refuse to certify completion if a dependency changed during the run.
    for path, expected in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    manifest.update(status='complete', completed=datetime.now(timezone.utc).isoformat())
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
