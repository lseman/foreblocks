"""ADF/KPSS on reconstructed EWT residuals and graph/forecast inputs."""
from pathlib import Path
import hashlib
import importlib.util
import json
import pickle
import sys
import time
import types
import warnings
import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.signal import savgol_filter
from statsmodels.tsa.stattools import adfuller,kpss
from statsmodels.stats.multitest import multipletests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'run1'
BASE=ROOT/'reviewer_response/physical_units_audit'

def classify(adf_p,kpss_p,alpha=.05):
    if adf_p<alpha and kpss_p>=alpha:return 'consistent_with_stationarity'
    if adf_p>=alpha and kpss_p<alpha:return 'consistent_with_nonstationarity'
    if adf_p<alpha and kpss_p<alpha:return 'conflicting_rejections'
    return 'inconclusive_neither_rejects'

def test_series(values):
    x=np.asarray(values,dtype=float)
    if not np.isfinite(x).all():raise ValueError('Nonfinite samples; no dropping/interpolation in tests')
    if np.std(x)<1e-12:raise ValueError('Constant series')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a=adfuller(x,maxlag=48,regression='c',autolag='AIC')
        k=kpss(x,regression='c',nlags='auto')
    messages=[str(w.message) for w in caught]
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std()),
        adf_statistic=float(a[0]),adf_p=float(a[1]),adf_lag=int(a[2]),adf_nobs=int(a[3]),
        adf_critical=a[4],adf_best_aic=float(a[5]),
        kpss_statistic=float(k[0]),kpss_p=float(k[1]),kpss_lag=int(k[2]),kpss_critical=k[3],
        kpss_p_bound=('p_le_0.01' if k[1]==.01 else 'p_ge_0.1' if k[1]==.1 else 'tabulated_interpolation'),
        classification=classify(a[1],k[1]),warnings=messages)

def main():
    OUT.mkdir(exist_ok=False)
    (OUT/'runner_source.py').write_text(Path(__file__).read_text())
    notebook=ROOT/'curt_copy_2.ipynb'
    source=''.join(json.loads(notebook.read_text())['cells'][11]['source'])
    prefix=source.split('\ncfg = CausalPipelineConfig(')[0]
    module=types.ModuleType('stationarity_graph_reconstruction')
    sys.modules[module.__name__]=module
    exec(compile(prefix,'notebook_graph_definitions','exec'),module.__dict__)
    sys.path.insert(0,str(BASE/'recovered_source'))
    from custom_ewt import EWT1D
    original=BASE/'recovered_source/dados_hidrologicos_ho_all.pkl'
    frame=pd.read_pickle(original)
    # Lowercase h is the supported equivalent alias in the installed pandas.
    cfg=module.CausalPipelineConfig(freq='h',drop_hours=[23,0],min_points=2000,n_jobs=1)
    analyzer=module.ReservoirCausalAnalyzerParallel(cfg)
    analyzer.build_aligned_series(frame)
    aligned=analyzer.series_raw
    dates=analyzer.index
    assert dates.is_unique and dates.is_monotonic_increasing
    with (BASE/'historical_transform_state.pkl').open('rb') as f:historical=pickle.load(f)
    with (ROOT/'time_series_dict.pkl').open('rb') as f:saved=pickle.load(f)
    manifest=dict(status='running',alpha=.05,
        adf=dict(regression='c',maxlag=48,autolag='AIC',null='unit root'),
        kpss=dict(regression='c',nlags='auto',null='level stationarity',
            p_value_limits='Statsmodels tabulates p in [0.01,0.1]; bounds are retained, not exact extreme p-values.'),
        interpretation='Per-series nominal 5% diagnostics. Consistent means ADF rejects unit root and KPSS does not reject level stationarity; not a proof. ADF BH q-values are additional within-scope/stage sensitivity, not a fix for Granger lag search. KPSS p-values are not BH-adjusted because tail bounds are censored.',
        scope='Graph reconstructed directly from chronological notebook analyzer alignment and EWT detrending. Full graph processing is descriptive over its full supplied interval. Graph training-only reconstruction uses first 4488 aligned observations and refits EWT/scaling only there. Forecast arrays preserve the saved sample order; those tests do not establish calendar-time stationarity or stationarity of graph inputs.',
        preprocessing='Remove EWT1D component0, N=5; standardize residual; graph SG49/order3/interp; forecast SG48/order3/interp. No extra differencing. RevIN not applied to these tests.',
        scipy=scipy.__version__,statsmodels=statsmodels.__version__,numpy=np.__version__,pandas=pd.__version__,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [notebook,original,BASE/'recovered_source/custom_ewt.py',ROOT/'time_series_dict.pkl']},
        aligned_graph_samples=len(dates),aligned_graph_reservoirs=len(aligned),
        graph_dates=[str(dates[0]),str(dates[-1])],
        training_graph_samples=4488,training_graph_dates=[str(dates[0]),str(dates[4487])])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[];series_store={};mapping=[]
    def evaluate(scope,stage,name,x):
        key=f'series_{len(mapping)}'
        series_store[key]=np.asarray(x,dtype=float)
        mapping.append(dict(key=key,scope=scope,stage=stage,reservoir=name))
        row=dict(scope=scope,stage=stage,reservoir=name)
        try:row.update(test_series(x))
        except (ValueError,np.linalg.LinAlgError) as exc:row.update(failure=str(exc))
        rows.append(row)
        with (OUT/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    for i,name in enumerate(sorted(aligned)):
        for scope,n in [('graph_full',len(dates)),('graph_training',4488)]:
            x=aligned[name].to_numpy(dtype=float)[:n]
            try:
                trend=EWT1D(x,N=5)[0][:,0]
                residual=x-trend
                scale=np.std(residual)
                if scale<1e-12:raise ValueError('Constant residual after EWT')
                z=(residual-residual.mean())/scale
                evaluate(scope,'post_ewt',name,z)
                evaluate(scope,'post_ewt_sg49',name,savgol_filter(z,49,3))
            except (ValueError,IndexError,np.linalg.LinAlgError) as exc:
                for stage in ('post_ewt','post_ewt_sg49'):
                    rows.append(dict(scope=scope,stage=stage,reservoir=name,failure=str(exc)))
        if i%20==0:print('Graph reservoir',i,'/',len(aligned),flush=True)
    for i,name in enumerate(sorted(saved)):
        state=historical[name]
        residual=(np.asarray(state['raw'])-np.asarray(state['trend'])-state['residual_mean'])/state['residual_std']
        np.testing.assert_allclose(savgol_filter(residual,48,3),saved[name],rtol=1e-8,atol=1e-8)
        evaluate('forecast_saved_order','post_ewt',name,residual)
        evaluate('forecast_saved_order','post_ewt_sg48',name,saved[name])
        if i%20==0:print('Forecast reservoir',i,'/',len(saved),flush=True)
    np.savez_compressed(OUT/'tested_series.npz',**series_store)
    (OUT/'series_mapping.json').write_text(json.dumps(mapping,indent=2,ensure_ascii=False)+'\n')
    results=pd.DataFrame(rows)
    results['adf_q_bh']=np.nan
    for _,group in results.groupby(['scope','stage']):
        idx=group.index[group.adf_p.notna()]
        if len(idx):results.loc[idx,'adf_q_bh']=multipletests(results.loc[idx,'adf_p'],method='fdr_bh')[1]
    results.to_csv(OUT/'results.csv',index=False)
    summary=[]
    for (scope,stage),g in results.groupby(['scope','stage']):
        valid=g[g.adf_p.notna() & g.kpss_p.notna()]
        summary.append(dict(scope=scope,stage=stage,total=len(g),valid=len(valid),
            failed=len(g)-len(valid),classifications=valid.classification.value_counts().to_dict(),
            adf_rejects=int((valid.adf_p<.05).sum()),kpss_rejects=int((valid.kpss_p<.05).sum()),
            consistent_after_adf_bh=int(((valid.adf_q_bh<.05)&(valid.kpss_p>=.05)).sum())))
    manifest.update(status='complete',summary=summary,test_rows=len(results))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
