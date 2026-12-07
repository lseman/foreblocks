from pathlib import Path
import json,pickle,ast
import numpy as np
import pandas as pd
R=Path('/data/dev/foreblocks/transfer_learning')
# Independently recompute all ablation scores.
observ=pd.read_csv(R/'6ac570d408c34c2766f0409c/figures/revised_model_observations.csv')
losses={};truth=None
for _,r in observ.iterrows():
    z=np.load(R/r.source); y=z['targets'][4:];p=z['predictions'][4:]
    assert p.shape==y.shape==(1388,5,1)
    if truth is None:truth=y
    np.testing.assert_array_equal(y,truth)
    loss=(p.astype(float)-y.astype(float))**2
    np.testing.assert_allclose(loss.mean(),r.mse,rtol=1e-5)
    losses.setdefault(r.configuration,[]).append(loss)
print('Ablation independently verified: rows',len(observ))
means={k:np.mean(v) for k,v in losses.items()}
for k in ['full','no_anchor','no_msconv','no_revin']:
    vals=np.array([v.mean() for v in losses[k]])
    print(k,vals.mean(),vals.std(ddof=1),'reduction',100*(1-means['full']/vals.mean()))
# Actual single-model RMSE and MAE from arrays.
full=observ[observ.configuration=='full']
metrics=[]
for r in full.itertuples():
    z=np.load(R/r.source);e=z['predictions'][4:].astype(float)-z['targets'][4:]
    metrics.append([np.mean(e*e),np.sqrt(np.mean(e*e)),np.mean(abs(e))])
print('full MSE/RMSE/MAE',np.mean(metrics,axis=0))
# Load exact bootstrap functions without importing project dependencies.
def fn(path,name):
    tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    env={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env);return env[name]
interval=fn(R/'reviewer_response/single_model_goal/report.py','interval')
for other in ['no_anchor','no_msconv']:
    a=np.stack(losses['full'])[...,0];b=np.stack(losses[other])[...,0]
    print('ablation CI72',other,interval(a-b,72)[:,-1])
boot=fn(R/'reviewer_response/msconv_regime_study/analyze.py','block_bootstrap')
for group in ['compact_transfer','second_transfer']:
    root=R/'reviewer_response'/group
    records=[json.loads(s) for s in (root/'run1/runs.jsonl').read_text().splitlines()]
    summary=pd.read_csv(root/'analysis/summary.csv'); rows=[];errs={}
    data=pickle.loads((R/'time_series_dict.pkl').read_bytes())
    for r in records:
        if r['phase']!='target':continue
        z=np.load(root/'run1'/(r['prefix']+'.npz'))
        values=np.asarray(data[r['target']],dtype=np.float32)
        origins=z['origins']
        np.testing.assert_array_equal(origins,np.arange(5611,7010))
        y=values[origins[:,None]+np.arange(5)]
        np.testing.assert_array_equal(y,z['targets'][...,0])
        e=z['predictions'].astype(float)-z['targets']
        errs.setdefault((r['target'],r['arm']),[]).append((r['seed'],e**2))
        rows.append(dict(target=r['target'],arm=r['arm'],seed=r['seed'],mse=np.mean(e**2)))
    frame=pd.DataFrame(rows)
    for (t,a),vs in frame.groupby(['target','arm']):
        saved=summary[(summary.target==t)&(summary.arm==a)].iloc[0]
        np.testing.assert_allclose(vs.mse.mean(),saved.mse,rtol=1e-10)
        np.testing.assert_allclose(vs.mse.std(),saved.mse_std,rtol=1e-10)
    print(group,': independently verified 27 scored arrays against raw target alignment and summary mean/std')
    for t in summary.target.unique():
        tab=frame[frame.target==t].pivot(index='seed',columns='arm',values='mse')
        print(t,'graph reduction',100*(1-tab.graph.mean()/tab.scratch.mean()),'wins',int((tab.graph<tab.scratch).sum()))
    # Verify all published transfer bootstrap confidence intervals.
    saved_ci=pd.read_csv(root/'analysis/paired_intervals.csv')
    for r in saved_ci.itertuples():
        other=r.comparison.split(' minus ')[1]
        a=np.stack([v for seed,v in sorted(errs[(r.target,'graph')])]).mean((2,3))[None,...,None]
        b=np.stack([v for seed,v in sorted(errs[(r.target,other)])]).mean((2,3))[None,...,None]
        delta,_=boot(a,b,np.ones((1,a.shape[2],1),bool),r.block)
        ci=np.quantile(delta[:,0,0],[.025,.975])
        np.testing.assert_allclose(ci,[r.ci_low,r.ci_high],rtol=1e-9,atol=1e-15)
    print(group,'all 18 bootstrap intervals reproduced')
