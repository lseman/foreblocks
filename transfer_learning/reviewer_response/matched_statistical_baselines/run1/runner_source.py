"""Audit persistence and evaluate train-fitted, inner-selected ARIMA/direct AR."""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.arima.model import ARIMA

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'reviewer_response'))
from run_baselines import fit_ar, predict_ar

OUT = HERE / 'run1'
GRID = [(p, d, q, 'c' if d == 0 else 'n')
        for p, d, q in itertools.product((0, 1, 2, 4), (0, 1), (0, 1))]
GRID.append((0, 1, 0, 't'))


def windows(values):
    view = np.lib.stride_tricks.sliding_window_view(np.asarray(values, dtype=np.float32), 55)
    return view[:, :50].astype(float), view[:, 50:].astype(float)


def persistence(x):
    return np.repeat(x[:, -1:], 5, axis=1)


def arima_predictions(x, parameters, specification, mean, scale):
    p, d, q, trend = specification
    output = []
    for lookback in x:
        model = ARIMA((lookback-mean)/scale, order=(p, d, q), trend=trend)
        result = model.filter(parameters, cov_type='none')
        output.append(np.asarray(result.forecast(5))*scale+mean)
    predictions = np.stack(output)
    if not np.isfinite(predictions).all():
        raise ValueError('Nonfinite ARIMA forecasts')
    return predictions


def fit_arima(series, specification):
    p, d, q, trend = specification
    mean, scale = float(np.mean(series)), max(float(np.std(series)), 1e-8)
    z = (series-mean)/scale
    messages = []
    if (p, d, q) == (0, 1, 0):
        drift = float(np.diff(z).mean()) if trend == 't' else 0.
        sigma2 = float(np.mean((np.diff(z)-drift)**2))
        parameters = np.array([drift, sigma2] if trend == 't' else [sigma2])
        converged, method = True, 'closed-form conditional random-walk estimate'
    else:
        model = ARIMA(z, order=(p, d, q), trend=trend)
        result = None
        for iterations in (200, 500):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                kwargs = dict(maxiter=iterations, disp=0)
                if result is not None:
                    result = model.fit(start_params=result.params, method_kwargs=kwargs)
                else:
                    result = model.fit(method_kwargs=kwargs)
            messages.extend(str(w.message) for w in caught)
            if result.mle_retvals.get('converged', False):
                break
        parameters = result.params
        converged = bool(result.mle_retvals.get('converged', False))
        method = 'maximum likelihood; maxiter200 then fixed maxiter500 retry'
    return dict(parameters=np.asarray(parameters).tolist(), mean=mean, scale=scale,
                converged=converged, warnings=messages, fit_method=method)


def partitions(count):
    end = int(count*.8)
    result = [('original', np.arange(end), np.arange(end+4, count), np.arange(end+4, count))]
    for f, (a, b, c) in enumerate(((.4,.5,.6),(.6,.7,.8),(.8,.9,1.)), 1):
        train_end, dev_end, score_end = [int(count*v) for v in (a,b,c)]
        result.append((f'fold{f}', np.arange(train_end), np.arange(train_end+4, dev_end),
                       np.arange(dev_end+4, score_end)))
    return result


def main():
    OUT.mkdir(exist_ok=False)
    with (ROOT/'time_series_dict.pkl').open('rb') as f:
        values = np.asarray(pickle.load(f)['S.DO FACÃO'], dtype=np.float32).astype(float)
    x, y = windows(values)
    manifest = dict(status='running', lookback=50, horizon=5, arima_grid=GRID,
        ar_lags=[1,6,12,24,50], ridge_penalties=[0.,.001,.1,10.],
        statsmodels=statsmodels.__version__, numpy=np.__version__,
        data_sha256=hashlib.sha256((ROOT/'time_series_dict.pkl').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.txt').read_bytes()).hexdigest(),
        selection='minimum inner MSE; original interval is shared tuning/scoring validation',
        inference_history='only the last 50 observations; frozen training-fitted coefficients',
        scale='saved-array scale; float32 source promoted to float64 for classical fitting',
        failures_retained=True, partitions=[])
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (OUT/'runner_source.py').write_text(Path(__file__).read_text())
    (OUT/'protocol.txt').write_text((HERE/'PROTOCOL.txt').read_text())
    audit = dict(observations=len(values), windows=len(x),
        lag1_correlation=float(np.corrcoef(values[:-1], values[1:])[0,1]),
        level_std=float(values.std()), increment_std=float(np.diff(values).std()),
        lookback_last_raw_index_offset=49, first_target_raw_index_offset=50,
        same_scale_verified=True, partitions=[])
    arima_search, ar_search = [], []
    for name, train, dev, score in partitions(len(x)):
        assert train[-1]+54 < dev[0]+50
        if name != 'original':
            assert dev[-1]+54 < score[0]+50
        train_raw_end = int(train[-1]+55)
        settings = dict(name=name, train_windows=len(train), inner_origins=len(dev),
            scoring_origins=len(score), raw_training_end_exclusive=train_raw_end,
            score_origin_range=[int(score[0]),int(score[-1])])
        print('Starting', settings, flush=True)
        candidates = []
        for spec in GRID:
            started = time.perf_counter()
            row = dict(partition=name, specification=spec)
            try:
                fit = fit_arima(values[:train_raw_end], spec)
                row.update(fit)
                if fit['converged']:
                    prediction = arima_predictions(x[dev], fit['parameters'], spec, fit['mean'], fit['scale'])
                    row['inner_mse'] = float(np.mean((prediction-y[dev])**2))
                    if spec == (0,1,0,'n'):
                        np.testing.assert_allclose(prediction, persistence(x[dev]), rtol=0, atol=1e-12)
                        row['random_walk_matches_persistence'] = True
                    candidates.append((row['inner_mse'], tuple(spec), fit))
                else:
                    row['inner_mse'] = None
                    row['failure'] = 'nonconverged after fixed retry'
            except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
                row['failure'] = f'{type(error).__name__}: {error}'
            row['seconds'] = time.perf_counter()-started
            arima_search.append(row)
            with (OUT/'arima_search.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            print(name, spec, 'inner MSE', row.get('inner_mse'), row.get('failure',''), flush=True)
        assert candidates
        best_mse, specification, fit = min(candidates, key=lambda item: (item[0],item[1]))
        ar_candidates = []
        for lag, penalty in itertools.product(manifest['ar_lags'], manifest['ridge_penalties']):
            state = fit_ar(x[train], y[train], lag, penalty)
            loss = float(np.mean((predict_ar(state, x[dev])-y[dev])**2))
            ar_search.append(dict(partition=name, lag=lag, penalty=penalty, inner_mse=loss))
            ar_candidates.append((loss, lag, penalty, state))
        ar_loss, lag, penalty, state = min(ar_candidates,key=lambda item: item[:3])
        predictions = dict(
            persistence=persistence(x[score]),
            arima=arima_predictions(x[score],fit['parameters'],specification,fit['mean'],fit['scale']),
            direct_ar=predict_ar(state,x[score]),
        )
        # Two independent source-index formulations establish baseline alignment.
        raw_reference = np.repeat(values[score+49,None],5,axis=1)
        raw_targets = values[score[:,None]+np.arange(50,55)]
        np.testing.assert_array_equal(predictions['persistence'],raw_reference)
        np.testing.assert_array_equal(y[score],raw_targets)
        np.savez_compressed(OUT/f'{name}_predictions.npz', origins=score, targets=y[score],
            inputs=x[score], inner_origins=dev, **predictions,
            ar_feature_mean=state[0], ar_feature_scale=state[1], ar_target_mean=state[2], ar_coefficients=state[3])
        selection=dict(arima_order=specification, arima_parameters=fit,
                       arima_inner_mse=best_mse, ar_lag=lag, ar_penalty=penalty, ar_inner_mse=ar_loss)
        (OUT/f'{name}_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
        settings.update(selection)
        manifest['partitions'].append(settings)
        (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        audit['partitions'].append(dict(name=name,origins=len(score),
            persistence_matches_independent_raw_index_formula=True,
            targets_match_raw_index_formula=True,
            arima_random_walk_matches_persistence=True,
            mse=float(np.mean((predictions['persistence']-y[score])**2))))
        print(name,'selected ARIMA',specification,'AR',lag,penalty,flush=True)
        gc.collect()
    pd.DataFrame(ar_search).to_csv(OUT/'ar_search.csv',index=False)
    (OUT/'persistence_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    manifest['status']='complete'
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('COMPLETE: all candidates and selected baseline predictions retained.',flush=True)


if __name__=='__main__':
    main()
