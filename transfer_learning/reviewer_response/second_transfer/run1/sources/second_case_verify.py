"""Reload every selected checkpoint and independently reconstruct scored windows."""
from __future__ import annotations
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'compact_transfer'))
import run as engine


def main():
    engine.torch.set_num_threads(2)
    out = HERE/'run1'
    manifest = json.loads((out/'manifest.json').read_text())
    records = [json.loads(line) for line in (out/'runs.jsonl').read_text().splitlines()]
    assert manifest['status']=='complete' and len(records)==39
    data_path = engine.ROOT/'time_series_dict.pkl'
    assert hashlib.sha256(data_path.read_bytes()).hexdigest()==manifest['data_sha256']
    data = pickle.loads(data_path.read_bytes())
    assert manifest['graph_source']=='MANSO'
    assert manifest['targets']==['JURUMIRIM','FUNIL','CAPIVARA']
    assert {(r['target'],r['arm'],r['seed']) for r in records if r['phase']=='target'} == {
        (t,a,s) for t in manifest['targets'] for a in ['scratch','graph','correlation'] for s in manifest['seeds']}
    sources = {(r['source'],r['seed']):r for r in records if r['phase']=='source'}
    for record in records:
        name = record['source'] if record['phase']=='source' else record['target']
        values = np.asarray(data[name], dtype=np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(values,55)
        origins = np.arange(50,len(values)-4)
        scoring = origins>=5611
        selection = (origins>=4488)&(origins+5<=5611)
        model = engine.native.load_model(out/(record['prefix']+'.pt'))
        assert engine.state_hash(engine.snapshot(model))==record['final_hash']
        pred = engine.native.predict(model,windows[scoring,:50,None].copy())
        with np.load(out/(record['prefix']+'.npz')) as saved:
            np.testing.assert_array_equal(saved['targets'],windows[scoring,50:,None])
            np.testing.assert_array_equal(saved['origins'],origins[scoring])
            np.testing.assert_allclose(pred,saved['predictions'],rtol=1e-5,atol=1e-6)
        val = engine.native.predict(model,windows[selection,:50,None].copy())
        mse = float(np.mean((val-windows[selection,50:,None])**2))
        np.testing.assert_allclose(mse,record['selection_mse'],rtol=1e-5,atol=1e-7)
        best = min(record['curve'],key=lambda r:r['selection_mse'])
        assert record['selected_epoch']==best['epoch']
        if record['phase']=='target' and record['arm']!='scratch':
            assert record['initial_hash']==record['source_checkpoint_hash']==sources[record['source'],record['seed']]['final_hash']
        del model
    (out/'verification.json').write_text(json.dumps(dict(status='passed',checkpoints=39,
        checks=['data hash','complete paired arms','independent window alignment',
                'checkpoint hashes','prediction reload','selection MSE reload',
                'best selection epoch','source initialization hashes']),indent=2)+'\n')
    print('PASS: all 39 checkpoints reproduce saved scoring predictions and selection MSE.')


if __name__=='__main__':
    main()
