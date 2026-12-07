"""Second transfer case: next original notebook group, without score screening."""
from __future__ import annotations

import ast
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'compact_transfer'))
import run as engine

GRAPH = 'MANSO'
TARGETS = ['JURUMIRIM', 'FUNIL', 'CAPIVARA']


def main():
    notebook_path = ROOT / 'transfer.ipynb'
    notebook = json.loads(notebook_path.read_text())
    output = ''.join(''.join(o.get('text', [])) for o in notebook['cells'][4]['outputs'])
    original_children = ast.literal_eval(output.split('MOTHER: MANSO\n  children: ', 1)[1].splitlines()[0])
    if original_children[:3] != TARGETS:
        raise ValueError('Second group no longer matches original notebook ranking')
    with (ROOT / 'time_series_dict.pkl').open('rb') as stream:
        data = pickle.load(stream)
    choices, _ = engine.select_correlation(data, targets=TARGETS)
    for name in set(TARGETS + [GRAPH] + list(choices.values())):
        values = engine.np.asarray(data[name])
        if values.shape != (7014,) or not engine.np.isfinite(values).all():
            raise ValueError(f'Invalid saved series: {name}')
    frozen = dict(created=datetime.now(timezone.utc).isoformat(),
        selection='Second ranked mother and first three children in original notebook cell 4 output',
        graph_source=GRAPH, targets=TARGETS, correlation_sources=choices,
        original_children=original_children, seeds=engine.SEEDS,
        target_score_screening=False, stopping_rule='One fixed group; retain all targets and runs',
        environment='/tmp/transfer-paper-repro-env/bin/python; local CUDA RTX 5090',
        notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        engine_sha256=hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(),
        graph_fitting_interval_verified=False, calendar_alignment_verified=False,
        scope='Additional within-dataset case, not an independent external validation; Jurumirim was a source in case 1')
    selection_path = HERE / 'frozen_selection.json'
    if selection_path.exists():
        previous = json.loads(selection_path.read_text())
        if any(previous[k] != v for k, v in frozen.items() if k != 'created'):
            raise ValueError('Selection differs from frozen protocol')
        frozen = previous
    else:
        selection_path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False)+'\n')
    engine.OUT = HERE / 'run1'
    engine.GRAPH = GRAPH
    engine.TARGETS = TARGETS
    select_correlation = engine.select_correlation
    engine.select_correlation = lambda values: select_correlation(values, targets=TARGETS)
    engine.main()
    out = engine.OUT
    for path in [Path(__file__), HERE / 'protocol.txt', selection_path]:
        (out/'sources'/path.name).write_bytes(path.read_bytes())
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['case_selection'] = frozen
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
