"""Retrospective physical-scale comparison of frozen transfer predictions.
Run with a Python environment containing numpy, pandas, pyarrow and matplotlib.
No model fitting, model selection, or future-trend forecasting is performed.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT = BASE / 'retrospective_comparison'
OUT.mkdir(exist_ok=True)
with (BASE / 'historical_transform_state.pkl').open('rb') as f:
    states = pickle.load(f)
with (BASE.parent.parent / 'time_series_dict.pkl').open('rb') as f:
    saved = pickle.load(f)
raw_path = BASE / 'recovered_source/dados_hidrologicos_ho_all_volumeutil_clean.parquet'
raw_df = pd.read_parquet(raw_path)
raw_df['din_instante'] = pd.to_datetime(raw_df['din_instante'])
assert not raw_df.duplicated(['nom_reservatorio', 'din_instante']).any()
rows, audits, hashes = [], [], {}
plots = {}
for case in ('compact_transfer', 'second_transfer'):
    run = BASE.parent / case / 'run1'
    records = [json.loads(s) for s in (run / 'runs.jsonl').read_text().splitlines()]
    for record in records:
        if record['phase'] != 'target':
            continue
        name = record['target']
        state = states[name]
        path = run / (record['prefix'] + '.npz')
        hashes[str(path.relative_to(BASE.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            pred, truth, origins = z['predictions'][:, :, 0].astype(float), z['targets'][:, :, 0], z['origins']
        idx = origins[:, None] + np.arange(pred.shape[1])[None, :]
        np.testing.assert_array_equal(truth, np.asarray(saved[name], dtype=np.float32)[idx])
        assert pred.shape == truth.shape and np.isfinite(pred).all()
        physical = state['trend'][idx] + state['residual_mean'] + state['residual_std'] * pred
        restored_truth = state['trend'][idx] + state['residual_mean'] + state['residual_std'] * truth
        original = raw_df.loc[raw_df.nom_reservatorio == name].set_index('din_instante')
        aligned = original.reindex(pd.DatetimeIndex(state['timestamps']))
        observed = aligned.val_volumeutil_raw.to_numpy()[idx]
        observed_intermediate = state['raw'][idx]
        valid = np.isfinite(observed)
        # Verify the intermediate truly agrees with raw records wherever supplied.
        np.testing.assert_allclose(observed_intermediate[valid], observed[valid], rtol=0, atol=1e-10)
        assert np.all(np.isfinite(physical))
        for lead in [0, *range(1, pred.shape[1]+1)]:
            mask = valid.copy()
            if lead:
                mask[:, np.arange(pred.shape[1]) != lead-1] = False
            error = (physical-observed)[mask]
            smoothing_error = (restored_truth-observed)[mask]
            rows.append(dict(case=case, target=name, arm=record['arm'], source=record['source'],
                seed=record['seed'], lead=lead, lead_definition='0=all; otherwise steps in saved nonchronological order',
                n_scored=int(mask.sum()), n_missing_raw=int((~valid).sum()) if lead==0 else int((~valid[:,lead-1]).sum()),
                mae_pp=float(np.mean(abs(error))), rmse_pp=float(np.sqrt(np.mean(error**2))),
                mse_pp2=float(np.mean(error**2)), bias_pp=float(error.mean()),
                restored_target_rmse_pp=float(np.sqrt(np.mean(smoothing_error**2)))))
        prefix = case + '_' + record['prefix']
        frame = pd.DataFrame(dict(target_index=idx.ravel(),
            last_input_index=np.repeat(origins-1,pred.shape[1]),
            lead=np.tile(np.arange(1,pred.shape[1]+1),len(origins)),
            target_timestamp=state['timestamps'][idx].ravel(),
            last_input_timestamp=np.repeat(state['timestamps'][origins-1],pred.shape[1]),
            observation_pp=observed.ravel(), intermediate_observation_pp=observed_intermediate.ravel(),
            prediction_pp=physical.ravel(), restored_processed_target_pp=restored_truth.ravel(),
            valid_raw_observation=valid.ravel()))
        frame.to_csv(OUT/(prefix+'.csv.gz'),index=False)
        if record['seed']==30100:
            plots[(case,name,record['arm'])]=(idx,physical,observed,state)
    for name in sorted({r['target'] for r in records if r['phase']=='target'}):
        state=states[name];t=pd.DatetimeIndex(state['timestamps']);delta=np.diff(t.asi8)/3.6e12
        cut=5611
        audits.append(dict(case=case,target=name,n_samples=len(t),
            n_backward_adjacent_steps=int((delta<0).sum()),n_forward_adjacent_steps=int((delta>0).sum()),
            first_input_timestamp=str(t[0]),last_input_timestamp=str(t[-1]),
            scoring_min_timestamp=str(t[cut:].min()),scoring_max_timestamp=str(t[cut:].max()),
            prefix_min_timestamp=str(t[:cut].min()),prefix_max_timestamp=str(t[:cut].max()),
            targets_at_or_before_last_input=int((t.asi8[np.arange(cut,len(t)-4)[:,None]+np.arange(5)] <= t.asi8[np.arange(cut,len(t)-4)-1,None]).sum()),
            chronological=False, raw_missing_all=int(raw_df.loc[raw_df.nom_reservatorio==name].set_index('din_instante').reindex(t).val_volumeutil_raw.isna().sum())))
metrics=pd.DataFrame(rows)
metrics.to_csv(OUT/'metrics_by_seed_and_lead.csv',index=False)
summary=metrics.groupby(['case','target','arm','lead'],as_index=False).agg(
    seeds=('seed','nunique'),mae_pp_mean=('mae_pp','mean'),mae_pp_sd=('mae_pp','std'),
    rmse_pp_mean=('rmse_pp','mean'),rmse_pp_sd=('rmse_pp','std'),
    mse_pp2_mean=('mse_pp2','mean'),restored_target_rmse_pp=('restored_target_rmse_pp','mean'),
    n_scored_per_seed=('n_scored','min'),n_missing_per_seed=('n_missing_raw','max'))
summary.to_csv(OUT/'summary.csv',index=False)
pd.DataFrame(audits).to_csv(OUT/'temporal_audit.csv',index=False)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
colors={'scratch':'#0072B2','graph':'#D55E00','correlation':'#009E73'}
for case in ('compact_transfer','second_transfer'):
    names=sorted({key[1] for key in plots if key[0]==case})
    fig,axes=plt.subplots(len(names),1,figsize=(12,9),layout='constrained')
    for ax,name in zip(axes,names):
        idx,_,obs,_=plots[(case,name,'scratch')]
        ax.plot(idx[:,4],obs[:,4],color='#222222',lw=1,label='Original observation')
        for arm in colors:
            idx,phys,obs,state=plots[(case,name,arm)]
            ax.plot(idx[:,4],phys[:,4],color=colors[arm],lw=.9,alpha=.8,label=arm.capitalize())
        ax.set_title(name);ax.set_ylabel('Useful volume (%)');ax.grid(alpha=.2)
        ax.set_xlabel('Target index in saved order (nonchronological); fifth sample lead')
    axes[0].legend(ncols=4,fontsize=9)
    fig.suptitle('Retrospective trend restoration; seed 30100; not chronological forecasting')
    for ext in ('png','pdf'):
        fig.savefig(OUT/(case+'_physical_comparison.'+ext),dpi=180)
    plt.close(fig)
manifest=dict(method='historical EWT trend + residual mean + residual std * saved prediction',
    raw_reference='val_volumeutil_raw from volumeutil_clean parquet; no cleaned/interpolated target substitution',
    raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),prediction_sha256=hashes,
    prediction_runs=len(hashes),target_alignment='exact float32 equality with saved series at archived origins + lead offset',
    missing_raw='Excluded identically across arms; no clipping or gap filling; forecast-origin/lead pairs scored with overlap retained',
    seed_aggregation='Mean and sample SD of separately scored seeds, no prediction ensemble',
    limitations=['Retrospective full-series trend restoration and preprocessing use future observations.',
    'Saved series are nonchronological after notebook sort_values(nom_reservatorio); steps are not hours.',
    'Original parquet filename contains generation data; only raw column of separate hydrological cleaning artifact is used.',
    'Metrics describe recovered historical arrays and do not validate chronological out-of-sample forecasting.',
    'No event interval prespecified; no event-specific performance claim.'],
    python=sys.version,numpy=np.__version__,pandas=pd.__version__)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(summary[summary.lead==0].to_string(index=False))
