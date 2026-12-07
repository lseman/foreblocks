"""Complete, paired summaries for the compact transfer experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'reviewer_response/msconv_regime_study'))
from analyze import block_bootstrap

RUN=HERE/'run1'
OUT=HERE/'analysis'


def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((RUN/'manifest.json').read_text())
    assert manifest['status']=='complete'
    records=[json.loads(s) for s in (RUN/'runs.jsonl').read_text().splitlines()]
    assert len(records)==39
    source_records={(r['source'],r['seed']):r for r in records if r['phase']=='source'}
    rows=[];errors={target:{arm:[] for arm in ['scratch','graph','correlation']} for target in manifest['targets']}
    reference={}
    for r in records:
        assert len(r['curve'])==20
        selected=min(r['curve'],key=lambda c:c['selection_mse'])
        assert selected['epoch']==r['selected_epoch'] and selected['selection_mse']==r['selection_mse']
        if r['phase']!='target':
            continue
        if r['source'] is not None:
            sr=source_records[r['source'],r['seed']]
            assert r['initial_hash']==r['source_checkpoint_hash']==sr['final_hash']
        with np.load(RUN/(r['prefix']+'.npz')) as z:
            truth=z['targets'].copy()
            assert truth.shape==z['predictions'].shape==(1399,5,1)
            assert z['origins'][0]==5611
            if r['target'] not in reference:reference[r['target']]=truth
            np.testing.assert_array_equal(reference[r['target']],truth)
            error=z['predictions'].astype(float)-truth
        errors[r['target']][r['arm']].append((r['seed'],error))
        row={k:r[k] for k in ['target','arm','seed','source','seconds','selected_epoch','selection_mse','source_training_seconds']}
        row.update(mse=float(np.mean(error**2)),mae=float(np.mean(abs(error))),
                   rmse=float(np.sqrt(np.mean(error**2))))
        rows.append(row)
    frame=pd.DataFrame(rows)
    # Amortize each selector's source pretraining only over targets using that source.
    frame['total_seconds']=frame.seconds
    for idx,r in frame.iterrows():
        if r.arm!='scratch':
            uses=len(frame[(frame.seed==r.seed)&(frame.arm==r.arm)&(frame.source==r.source)])
            frame.loc[idx,'total_seconds']+=r.source_training_seconds/uses
    frame.to_csv(OUT/'runs.csv',index=False)
    summary=frame.groupby(['target','arm']).agg(mse=('mse','mean'),mse_std=('mse','std'),
        mae=('mae','mean'),rmse=('rmse','mean'),target_seconds=('seconds','mean'),
        total_seconds=('total_seconds','mean'),selected_epoch=('selected_epoch','mean'),runs=('seed','count'))
    summary.to_csv(OUT/'summary.csv')
    assert (summary.runs==3).all()
    comparisons=[];intervals=[];convergence=[]
    for target in manifest['targets']:
        losses={arm:np.stack([e for seed,e in sorted(values)])**2 for arm,values in errors[target].items()}
        paired=frame[frame.target==target].pivot(index='seed',columns='arm',values='mse')
        for arm in ['graph','correlation']:
            comparisons.append(dict(target=target,comparison=f'{arm} minus scratch',
                relative_mse_reduction_pct=float(100*(1-paired[arm].mean()/paired.scratch.mean())),
                delta_mse=float((paired[arm]-paired.scratch).mean()),
                paired_wins=int((paired[arm]<paired.scratch).sum()),seeds=3))
        comparisons.append(dict(target=target,comparison='graph minus correlation',
            relative_mse_reduction_pct=float(100*(1-paired.graph.mean()/paired.correlation.mean())),
            delta_mse=float((paired.graph-paired.correlation).mean()),
            paired_wins=int((paired.graph<paired.correlation).sum()),seeds=3))
        for other in ['scratch','correlation']:
            a=losses['graph'].mean((2,3))[None,...,None]
            b=losses[other].mean((2,3))[None,...,None]
            masks=np.ones((1,a.shape[2],1),dtype=bool)
            for block in [24,72,168]:
                delta,reduction=block_bootstrap(a,b,masks,block)
                ci=np.quantile(delta[:,0,0],[.025,.975])
                intervals.append(dict(target=target,comparison=f'graph minus {other}',block=block,
                    delta_mse=float((a-b).mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),
                    draws=len(delta)))
        for seed in manifest['seeds']:
            scratch=next(r for r in records if r['phase']=='target' and r['target']==target and r['arm']=='scratch' and r['seed']==seed)
            threshold=scratch['selection_mse']
            for arm in ['graph','correlation']:
                r=next(r for r in records if r['phase']=='target' and r['target']==target and r['arm']==arm and r['seed']==seed)
                hit=next((c for c in r['curve'] if c['selection_mse']<=threshold),None)
                convergence.append(dict(target=target,arm=arm,seed=seed,
                    threshold=scratch['selection_mse'],reached=hit is not None,
                    epoch=None if hit is None else hit['epoch'],seconds=None if hit is None else hit['seconds']))
    pd.DataFrame(comparisons).to_csv(OUT/'comparisons.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'paired_intervals.csv',index=False)
    pd.DataFrame(convergence).to_csv(OUT/'convergence.csv',index=False)
    timing=frame.groupby('arm').agg(target_seconds=('seconds','mean'),total_seconds=('total_seconds','mean'))
    timing.to_csv(OUT/'timing.csv')
    print(summary.to_string())
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(timing.to_string())
    print(pd.DataFrame(convergence).groupby('arm').reached.sum().to_dict())


if __name__=='__main__':
    main()
