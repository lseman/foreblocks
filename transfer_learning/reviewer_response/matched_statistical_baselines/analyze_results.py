"""Compare selected statistical baselines with frozen neural predictions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'reviewer_response/msconv_regime_study'))
import analyze as regime

RUN = HERE/'run1'
OUT = HERE/'analysis'
REGIMES = ['all','high_persistence_error','other_persistence_error']
CLASSICAL = ['persistence','arima','direct_ar']


def combined_data(name):
    arrays, masks, folds, persistence, thresholds = (
        regime.original_dataset() if name=='original_validation' else regime.rolling_dataset())
    indices = [regime.REGIMES.index(r) for r in REGIMES]
    masks = masks[...,indices]
    for arm in CLASSICAL:
        errors=[]
        for fold in folds:
            with np.load(RUN/f'{fold}_predictions.npz') as saved:
                error=saved[arm]-saved['targets']
                expected=arrays['msconv'][len(errors),0]+saved['targets']
                assert expected.shape==error.shape
                # Target identity is checked separately against each saved neural run.
                if name=='original_validation':
                    path=ROOT/'reviewer_response/single_model_goal/anchor_run1/confirmation_anchor_msconv_13100.npz'
                    with np.load(path) as neural:
                        np.testing.assert_array_equal(neural['targets'][4:,...,0],saved['targets'])
                else:
                    path=ROOT/f'reviewer_response/msconv_regime_study/run1/{fold}_msconv_22100.npz'
                    with np.load(path) as neural:
                        np.testing.assert_array_equal(neural['targets'][...,0],saved['targets'])
                        np.testing.assert_array_equal(neural['scoring_origins'],saved['origins'])
                errors.append(error)
        deterministic=np.stack(errors)
        if arm=='persistence':
            # The earlier loader returns target minus anchor; here errors are forecast minus target.
            np.testing.assert_allclose(deterministic,-persistence,rtol=1e-5,atol=1e-7)
        # Broadcast only to pair bootstrap seeds; this does not create statistical runs.
        arrays[arm]=np.repeat(deterministic[:,None],arrays['msconv'].shape[1],axis=1)
    return arrays,masks,folds,thresholds


def summarize(name):
    arrays,masks,folds,thresholds=combined_data(name)
    rows,intervals,seed_rows=[],[],[]
    for r,reg in enumerate(REGIMES):
        for foldidx,fold in [(None,'pooled')]+list(enumerate(folds)):
            mask=masks[...,r] if foldidx is None else masks[foldidx:foldidx+1,:,r]
            flatmask=mask.ravel()
            for arm,error in arrays.items():
                selected=error if foldidx is None else error[foldidx:foldidx+1]
                selected=selected.transpose(1,0,2,3).reshape(error.shape[1],-1,5)[:,flatmask]
                for leadidx,lead in enumerate(regime.LEADS):
                    loss=regime.lead_metrics(selected**2)[...,leadidx].mean(1)
                    mae=regime.lead_metrics(np.abs(selected))[...,leadidx].mean(1)
                    rows.append(dict(dataset=name,fold=fold,regime=reg,lead=lead,model=arm,
                        origins=int(flatmask.sum()),mse=float(loss.mean()),
                        rmse=float(np.sqrt(loss).mean()),mae=float(mae.mean()),
                        mse_std=None if arm in CLASSICAL else float(loss.std(ddof=1)),
                        models=1 if arm in CLASSICAL else len(loss)))
        mask=masks[...,r]
        for control in CLASSICAL:
            a=((arrays['msconv']**2).mean(-1)*mask[:,None]).sum((0,2))/mask.sum()
            b=((arrays[control]**2).mean(-1)*mask[:,None]).sum((0,2))/mask.sum()
            for idx,(aa,bb) in enumerate(zip(a,b)):
                seed_rows.append(dict(dataset=name,regime=reg,control=control,seed_index=idx,
                    proposed_mse=float(aa),control_mse=float(bb),delta_mse=float(aa-bb)))
    for control in CLASSICAL:
        a=regime.lead_metrics(arrays['msconv']**2)
        b=regime.lead_metrics(arrays[control]**2)
        for block in (24,72,168):
            differences,reductions=regime.block_bootstrap(a,b,masks,block)
            for r,reg in enumerate(REGIMES):
                for c,lead in enumerate(regime.LEADS):
                    low,high=np.nanquantile(differences[:,c,r],[.025,.975])
                    rl,rh=np.nanquantile(reductions[:,c,r],[.025,.975])
                    intervals.append(dict(dataset=name,comparison=f'proposed minus {control}',
                        regime=reg,lead=lead,block=block,ci_low=float(low),ci_high=float(high),
                        reduction_ci_low_pct=float(rl),reduction_ci_high_pct=float(rh),
                        valid_draws=int(np.isfinite(differences[:,c,r]).sum()),draws=len(differences)))
    return rows,intervals,seed_rows


def main():
    OUT.mkdir(exist_ok=True)
    assert json.loads((RUN/'manifest.json').read_text())['status']=='complete'
    gathered=[[],[],[]]
    for name in ['original_validation','rolling']:
        print('Analyzing',name,flush=True)
        for dest,values in zip(gathered,summarize(name)):
            dest.extend(values)
    metrics,intervals,seeds=[pd.DataFrame(r) for r in gathered]
    for name,frame in [('metrics',metrics),('intervals',intervals),('paired_seeds',seeds)]:
        frame.to_csv(OUT/f'{name}.csv',index=False)
    summary={}
    for name in ['original_validation','rolling']:
        subset=metrics[(metrics.dataset==name)&(metrics.fold=='pooled')&
                       (metrics.regime=='all')&(metrics.lead=='all')].set_index('model')
        summary[name]={}
        for model,row in subset.iterrows():
            summary[name][model]=dict(mse=row.mse,rmse=row.rmse,mae=row.mae)
        for control in CLASSICAL:
            summary[name][control]['proposed_mse_reduction_pct']=float(100*(1-subset.loc['msconv','mse']/subset.loc[control,'mse']))
            ss=seeds[(seeds.dataset==name)&(seeds.regime=='all')&(seeds.control==control)]
            summary[name][control]['proposed_seed_wins']=int((ss.delta_mse<0).sum())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
