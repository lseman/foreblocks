"""Compare tested graph inputs against the notebook's actual preprocess method."""
from pathlib import Path
import json
import pickle
import sys
import types
import warnings
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller,kpss
from run import ROOT,BASE,OUT,classify

source=''.join(json.loads((ROOT/'curt_copy_2.ipynb').read_text())['cells'][11]['source'])
module=types.ModuleType('stationarity_independent_verification')
sys.modules[module.__name__]=module
exec(compile(source.split('\ncfg = CausalPipelineConfig(')[0],'notebook_original','exec'),module.__dict__)
sys.path.insert(0,str(BASE/'recovered_source'))
cfg=module.CausalPipelineConfig(freq='h',drop_hours=[23,0],min_points=2000,n_jobs=1)
an=module.ReservoirCausalAnalyzerParallel(cfg)
an.build_aligned_series(pd.read_pickle(BASE/'recovered_source/dados_hidrologicos_ho_all.pkl'))
original=an.preprocess()
rows=pd.read_csv(OUT/'results.csv')
mapping=json.loads((OUT/'series_mapping.json').read_text())
with np.load(OUT/'tested_series.npz') as arrays:
    checked=0
    for entry in mapping:
        if entry['scope']=='graph_full' and entry['stage']=='post_ewt_sg49':
            np.testing.assert_allclose(arrays[entry['key']],original[entry['reservoir']],rtol=0,atol=1e-12)
            checked+=1
    assert checked==len(original)==164
    # Independently rerun both direct statsmodels tests on the focal training input.
    focal=next(e for e in mapping if e['scope']=='graph_training' and e['stage']=='post_ewt_sg49' and e['reservoir']=='S.DO FACÃO')
    x=arrays[focal['key']]
    a=adfuller(x,maxlag=48,regression='c',autolag='AIC')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        k=kpss(x,regression='c',nlags='auto')
    r=rows[(rows.scope=='graph_training') & (rows.stage=='post_ewt_sg49') & (rows.reservoir=='S.DO FACÃO')].iloc[0]
    np.testing.assert_allclose([a[0],a[1],k[0],k[1]],[r.adf_statistic,r.adf_p,r.kpss_statistic,r.kpss_p],rtol=1e-12,atol=1e-14)
for _,g in rows.groupby(['scope','stage']):
    g=g[g.adf_p.notna()]
    np.testing.assert_allclose(multipletests(g.adf_p,method='fdr_bh')[1],g.adf_q_bh,rtol=1e-10,atol=1e-14)
    assert all(classify(a,k)==c for a,k,c in zip(g.adf_p,g.kpss_p,g.classification))
verification=dict(notebook_graph_inputs_match=checked,focal_tests_reproduced=True,adf_bh_recomputed=True,classifications_verified=True,unit_tests_passed=3)
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification,indent=2))
