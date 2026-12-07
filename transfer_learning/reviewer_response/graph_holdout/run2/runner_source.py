"""Independent chronological graph diagnostic; no forecasting retraining."""
from pathlib import Path
import hashlib
import itertools
import json
import pickle
import time
import warnings
import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
from statsmodels.stats.multitest import multipletests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'run2'
MAXLAG=48
CUT=2692
END=4488

def lagged(x, maxlag=MAXLAG):
    return np.lib.stride_tricks.sliding_window_view(x,maxlag+1)[:,::-1].copy()

def ftest_from_gram(g, n, p):
    # columns: target now, intercept, target lags 1..48, source lags 1..48
    restricted=[1]+list(range(2,2+p))
    unrestricted=restricted+list(range(2+MAXLAG,2+MAXLAG+p))
    def rss(idx):
        a=g[np.ix_(idx,idx)];b=g[idx,0]
        with warnings.catch_warnings():
            warnings.simplefilter('error',linalg.LinAlgWarning)
            coef=linalg.solve(a,b,assume_a='pos')
        return float(g[0,0]-b@coef)
    r,u=rss(restricted),rss(unrestricted)
    if n<=len(unrestricted) or u<=1e-10 or r<u-1e-7:
        raise ValueError('Degenerate regression')
    f=max(0.,(r-u)/p)/(u/(n-len(unrestricted)))
    return float(stats.f.sf(f,p,n-len(unrestricted))),float(f)

def pair_gram(target,source):
    a=np.column_stack([target[:,0],np.ones(len(target)),target[:,1:],source[:,1:]])
    a=a[np.isfinite(a).all(axis=1)]
    if len(a)<10*MAXLAG:
        raise ValueError('Fewer than 480 complete regression rows')
    return a.T@a,len(a)

def ranking(edges,names,weight):
    out=pd.DataFrame({'node':names})
    grouped=edges.groupby('source')[weight].agg(['sum','count'])
    out=out.join(grouped,on='node').fillna({'sum':0.,'count':0})
    out=out.rename(columns={'sum':'out_strength','count':'out_degree'})
    out=out.sort_values(['out_strength','node'],ascending=[False,True]).reset_index(drop=True)
    out['rank']=np.arange(1,len(out)+1)
    return out

def main():
    OUT.mkdir(exist_ok=False)
    (OUT/'runner_source.py').write_text(Path(__file__).read_text())
    raw_path=ROOT/'reviewer_response/physical_units_audit/recovered_source/dados_hidrologicos_ho_all_volumeutil_clean.parquet'
    state_path=ROOT/'reviewer_response/physical_units_audit/historical_transform_state.pkl'
    with state_path.open('rb') as f:state=pickle.load(f)
    dates=pd.DatetimeIndex(state['S.DO FACÃO']['timestamps']).sort_values()
    assert dates.is_unique and dates.is_monotonic_increasing
    raw=pd.read_parquet(raw_path)
    raw['din_instante']=pd.to_datetime(raw.din_instante)
    raw=raw[raw.nom_reservatorio.isin(state)]
    assert not raw.duplicated(['din_instante','nom_reservatorio']).any()
    level=raw.pivot(index='din_instante',columns='nom_reservatorio',values='val_volumeutil_raw').reindex(dates)
    # First differences use adjacent retained samples, not assumed hourly lags.
    # No smoothing, full-series decomposition, interpolation, or holdout-fitted scaling.
    diff=level.diff()
    eligible=[c for c in diff if diff[c].iloc[1:CUT].notna().mean()>=.95
              and diff[c].iloc[1:CUT].std()>1e-8]
    mean=diff[eligible].iloc[1:CUT].mean();scale=diff[eligible].iloc[1:CUT].std(ddof=0)
    z=(diff[eligible]-mean)/scale
    names=sorted(eligible)
    train=z[names].iloc[1:CUT].to_numpy();test=z[names].iloc[CUT+1:END].to_numpy()
    manifest=dict(status='running',raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numpy=np.__version__,pandas=pd.__version__,candidate_series=len(names),
        excluded_series=sorted(set(level)-set(names)),
        discovery=dict(start=str(dates[1]),end=str(dates[CUT-1]),sample_indices=[1,CUT-1]),
        confirmation=dict(start=str(dates[CUT]),end=str(dates[END-1]),sample_indices=[CUT,END-1]),
        boundary_difference_excluded=True,
        protocol='Separate graph robustness diagnostic on chronological raw useful-volume increments. Both intervals are within the proposed 4488-sample training prefix. Discovery-only scaling and >=95% finite/positive-variance eligibility. Missing raw observations are not filled. Lagged regression rows must be finite through all 48 lags; regressions need >=480 rows. Discovery screens top10 neighbors by absolute correlation across +/-300 retained-sample lags, tests both directions of union. For each directed candidate select minimum discovery F-test p across lags1..48, freeze lag; exactly one confirmation F-test per candidate, BH across all successful confirmation tests, failures assigned p=1. q<=.01. Rank by discovery correlation weights on confirmed edges; also report original-style global cap500 then weight>=.12. Intervals have no shared raw observations in their lagged designs. Differencing mitigates trends but is not a proof of stationarity. No rainfall/operational conditioning; pairwise predictive dependence, not identified physical causation. This is a new graph diagnostic and does not validate historical forecasting scores.',
        alpha=.01,maxlag=MAXLAG)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    corr=np.zeros((len(names),len(names)))
    for i,j in itertools.combinations(range(len(names)),2):
        a,b=train[:,i],train[:,j];ma,mb=np.isfinite(a),np.isfinite(b)
        cc=signal.correlate(np.nan_to_num(a),np.nan_to_num(b),method='fft')
        nn=signal.correlate(ma.astype(float),mb.astype(float),method='fft')
        mid=len(a)-1;idx=np.arange(mid-300,mid+301)
        scores=np.divide(cc[idx],nn[idx],out=np.zeros(601),where=nn[idx]>=480)
        corr[i,j]=corr[j,i]=float(np.max(abs(scores)))
    pairs=set()
    for i in range(len(names)):
        for j in sorted((j for j in range(len(names)) if j!=i),key=lambda j:(-corr[i,j],names[j]))[:10]:
            pairs.add(tuple(sorted((i,j))))
    pd.DataFrame(corr,index=names,columns=names).to_csv(OUT/'discovery_correlations.csv')
    print('Eligible series',len(names),'directed candidates',len(pairs)*2,flush=True)
    train_lags=[lagged(train[:,i]) for i in range(len(names))]
    test_lags=[lagged(test[:,i]) for i in range(len(names))]
    rows=[]
    for k,(i,j) in enumerate(sorted(pairs)):
        for source,target in [(i,j),(j,i)]:
            row=dict(source=names[source],target=names[target],weight=float(corr[i,j]))
            try:
                g,n=pair_gram(train_lags[target],train_lags[source])
                choices=[]
                for p in range(1,MAXLAG+1):
                    try:
                        pv,f=ftest_from_gram(g,n,p);choices.append((pv,p,f))
                    except (ValueError,linalg.LinAlgError,linalg.LinAlgWarning):
                        pass
                if not choices:raise ValueError('No valid discovery lag')
                pv,p,f=min(choices)
                row.update(discovery_p=pv,selected_lag=p,discovery_n=n)
                g,n=pair_gram(test_lags[target],test_lags[source])
                pv,f=ftest_from_gram(g,n,p)
                row.update(confirmation_p=pv,confirmation_f=f,confirmation_n=n)
            except (ValueError,linalg.LinAlgError,linalg.LinAlgWarning) as exc:
                row.update(confirmation_p=1.,failure=str(exc))
            rows.append(row)
        if k%100==0:print('Pairs',k,'/',len(pairs),flush=True)
    frame=pd.DataFrame(rows)
    frame['confirmation_q']=multipletests(frame.confirmation_p,method='fdr_bh')[1]
    frame['confirmed']=frame.confirmation_q<=.01
    frame.to_csv(OUT/'edges.csv',index=False)
    confirmed=frame[frame.confirmed].sort_values(['confirmation_q','confirmation_p','source','target'])
    for mode,edges in [('all_confirmed',confirmed),('cap500_weight012',confirmed.head(500).loc[lambda x:x.weight>=.12])]:
        ranks=ranking(edges,names,'weight');ranks.to_csv(OUT/f'{mode}_ranking.csv',index=False)
        selected=ranks[ranks.node=='S.DO FACÃO'].iloc[0]
        manifest[mode]=dict(edges=len(edges),winner=ranks.iloc[0].node,
            serra_do_facao_rank=int(selected['rank']),serra_do_facao_out_strength=float(selected.out_strength),
            serra_do_facao_out_degree=int(selected.out_degree))
    manifest.update(status='complete',directed_candidates=len(frame),confirmed_edges=int(frame.confirmed.sum()),
        failed_candidates=int(frame.failure.notna().sum()) if 'failure' in frame else 0)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
