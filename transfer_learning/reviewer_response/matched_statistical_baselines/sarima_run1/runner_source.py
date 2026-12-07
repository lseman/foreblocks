"""Exploratory SARIMA comparison on the frozen matched-baseline partitions."""
from __future__ import annotations
import hashlib
import itertools
import json
import pickle
import time
import warnings
from pathlib import Path
import numpy as np
import statsmodels
from statsmodels.tsa.arima.model import ARIMA
from run import ROOT, HERE, partitions, windows

OUT = HERE / 'sarima_run1'
# Frozen before scoring: periods are sample lags, not assumed calendar cycles.
GRID = [(order, seasonal) for order in [(1,0,0), (1,0,1)]
        for seasonal in [(1,0,0,s) for s in (6,12,24)] + [(0,0,1,s) for s in (6,12,24)]]

def forecast(x, params, order, seasonal, mean, scale):
    out = np.stack([np.asarray(ARIMA((row-mean)/scale, order=order,
        seasonal_order=seasonal, trend='c').filter(params, cov_type='none').forecast(5))
        for row in x]) * scale + mean
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite forecasts')
    return out

def main():
    OUT.mkdir(exist_ok=False)
    (OUT/'runner_source.py').write_text(Path(__file__).read_text())
    source = ROOT/'time_series_dict.pkl'
    with source.open('rb') as f:
        values = np.asarray(pickle.load(f)['S.DO FACÃO'], dtype=np.float32).astype(float)
    x, y = windows(values)
    manifest = dict(status='running', grid=GRID, statsmodels=statsmodels.__version__,
        data_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        protocol='Train-only coefficients and normalization; minimum inner MSE; frozen coefficients filtered on each 50-sample history; five-step forecasts. Original interval is shared tuning/scoring validation. Periods 6/12/24 are exploratory sample lags, not verified calendar cycles. Nonconverged fits excluded after maxiter200/500 retry.',
        partitions=[])
    def save():
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    save()
    for name, train, dev, score in partitions(len(x)):
        series = values[:train[-1]+55]
        mean, scale = float(series.mean()), max(float(series.std()),1e-8)
        candidates = []
        for order, seasonal in GRID:
            started = time.perf_counter()
            row = dict(partition=name, order=order, seasonal_order=seasonal, warnings=[])
            try:
                model = ARIMA((series-mean)/scale, order=order, seasonal_order=seasonal, trend='c')
                fit = None
                for iterations in (200,500):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        fit = model.fit(start_params=None if fit is None else fit.params,
                            method_kwargs=dict(maxiter=iterations,disp=0))
                    row['warnings'].extend(str(w.message) for w in caught)
                    if fit.mle_retvals.get('converged',False):
                        break
                row['converged'] = bool(fit.mle_retvals.get('converged',False))
                row['parameters'] = fit.params.tolist()
                if not row['converged']:
                    raise ValueError('Nonconverged after retry')
                pred = forecast(x[dev], fit.params, order, seasonal, mean, scale)
                row['inner_mse'] = float(np.mean((pred-y[dev])**2))
                candidates.append(row)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                row['failure'] = str(exc)
            row['seconds'] = time.perf_counter()-started
            with (OUT/'search.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            print(name, order, seasonal, row.get('inner_mse'),row.get('failure',''),flush=True)
        if not candidates:
            raise RuntimeError(f'No converged candidates for {name}')
        best = min(candidates,key=lambda r:r['inner_mse'])
        pred = forecast(x[score],best['parameters'],best['order'],best['seasonal_order'],mean,scale)
        with np.load(HERE/'run1'/f'{name}_predictions.npz') as previous:
            np.testing.assert_array_equal(previous['origins'],score)
            np.testing.assert_array_equal(previous['targets'],y[score])
        np.savez_compressed(OUT/f'{name}_predictions.npz',origins=score,targets=y[score],sarima=pred)
        error = pred-y[score]
        selected = dict(name=name,selection=best,mean=mean,scale=scale,
            origins=len(score),mse=float(np.mean(error**2)),mae=float(np.mean(abs(error))),
            per_lead_mse=np.mean(error**2,axis=0).tolist())
        manifest['partitions'].append(selected)
        save()
        print('SELECTED',name,selected,flush=True)
    rolling = [p for p in manifest['partitions'] if p['name']!='original']
    manifest['pooled_temporal_mse'] = float(np.average([p['mse'] for p in rolling],weights=[p['origins'] for p in rolling]))
    manifest['pooled_temporal_mae'] = float(np.average([p['mae'] for p in rolling],weights=[p['origins'] for p in rolling]))
    manifest['status']='complete'
    save()

if __name__=='__main__':
    main()
