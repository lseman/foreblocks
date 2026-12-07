"""Extend five-step rolling evaluation without refitting or reselecting ARIMA."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from run import HERE, ROOT, arima_predictions, partitions, persistence, windows

OUT = HERE/'extended_rolling_run1'

def metrics(pred, target):
    e = pred-target
    return dict(origins=len(e), mse=float(np.mean(e**2)),
                rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
                per_lead_mse=np.mean(e**2,axis=0).tolist())

def main():
    OUT.mkdir(exist_ok=False)
    source=ROOT/'time_series_dict.pkl'
    with source.open('rb') as f:
        values=np.asarray(pickle.load(f)['S.DO FACÃO'],dtype=np.float32).astype(float)
    x,y=windows(values)
    manifest=dict(status='running',horizon=5,lookback=50,stride=1,
        protocol='Extend each temporal fold from its existing scoring start to the last complete five-step target. Frozen original train-fitted, inner-selected ARIMA. No refitting or new selection. Each origin observes only its 50 preceding samples; forecast all five steps jointly without future updates. Extended folds overlap and are not pooled. Newly added origins for early folds were scoring data in later historical folds: this is a diagnostic, not new untouched data.',
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),folds=[])
    (OUT/'runner_source.py').write_text(Path(__file__).read_text())
    for name,train,dev,score in partitions(len(x)):
        if name=='original':
            continue
        selected=json.loads((HERE/'run1'/f'{name}_selection.json').read_text())
        fit=selected['arima_parameters']
        origins=np.arange(score[0],len(x))
        assert train[-1]+54 < dev[0]+50
        assert dev[-1]+54 < origins[0]+50
        pred=arima_predictions(x[origins],fit['parameters'],selected['arima_order'],fit['mean'],fit['scale'])
        naive=persistence(x[origins])
        with np.load(HERE/'run1'/f'{name}_predictions.npz') as old:
            np.testing.assert_array_equal(origins[:len(score)],old['origins'])
            np.testing.assert_array_equal(y[score],old['targets'])
            np.testing.assert_allclose(pred[:len(score)],old['arima'],rtol=0,atol=1e-12)
        np.savez_compressed(OUT/f'{name}_predictions.npz',origins=origins,targets=y[origins],arima=pred,persistence=naive)
        row=dict(name=name,origin_range=[int(origins[0]),int(origins[-1])],
            original_origins=len(score),added_origins=len(origins)-len(score),
            arima_order=selected['arima_order'],original_predictions_reproduced=True,
            arima=metrics(pred,y[origins]),persistence=metrics(naive,y[origins]),blocks=[])
        # Chronological blocks expose changes hidden by the full-period mean.
        for start in range(0,len(origins),692):
            end=min(start+692,len(origins))
            row['blocks'].append(dict(origin_range=[int(origins[start]),int(origins[end-1])],
                arima=metrics(pred[start:end],y[origins[start:end]]),
                persistence=metrics(naive[start:end],y[origins[start:end]])))
        manifest['folds'].append(row)
        (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(row),flush=True)
    manifest['status']='complete'
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['Extended five-step rolling evaluation', '',
        'Frozen parameters and orders; stride 1; 50 observed samples per origin.',
        'Overlapping extended folds are reported separately, never pooled.',
        'These are additional windows from the existing saved series, not new independent data.', '',
        '| Frozen fit | Origins | Added | ARIMA MSE | Persistence MSE |',
        '|---|---:|---:|---:|---:|']
    for row in manifest['folds']:
        lines.append(f"| {row['name']} | {row['arima']['origins']} | {row['added_origins']} | {row['arima']['mse']:.6f} | {row['persistence']['mse']:.6f} |")
    (OUT/'FINDINGS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
