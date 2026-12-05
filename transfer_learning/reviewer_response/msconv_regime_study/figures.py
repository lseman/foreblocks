"""Publication figure for complete MSConv regime contrasts, with source CSV."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]/'6ac570d408c34c2766f0409c'
REGIMES=['all','high_persistence_error','other_persistence_error',
         'high_volatility','high_trend','high_last_jump']
LABELS=['All origins','High persistence error','Other persistence errors',
        'High input volatility','High lookback change','High last increment']


def main():
    metrics=pd.read_csv(HERE/'analysis/metrics.csv',dtype={'lead':str})
    intervals=pd.read_csv(HERE/'analysis/intervals.csv',dtype={'lead':str})
    rows=[]
    for dataset,control in [('original_validation','no_msconv'),('rolling','no_msconv'),('rolling','no_fft')]:
        subset=metrics[(metrics.dataset==dataset)&(metrics.fold=='pooled')&(metrics.lead=='all')]
        pivot=subset.pivot(index='regime',columns='arm',values='mse')
        ci=intervals[(intervals.dataset==dataset)&(intervals.comparison==control)
                     &(intervals.lead=='all')&(intervals.confidence==.95)&(intervals.block==72)].set_index('regime')
        for regime in REGIMES:
            rows.append(dict(dataset=dataset,control=control,regime=regime,
                delta_mse=pivot.loc[regime,'msconv']-pivot.loc[regime,control],
                msconv_mse=pivot.loc[regime,'msconv'],control_mse=pivot.loc[regime,control],
                ci_low=ci.loc[regime,'ci_low'],ci_high=ci.loc[regime,'ci_high']))
    data=pd.DataFrame(rows)
    data.to_csv(PAPER/'figures/msconv_regime_contrasts.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.9),sharey=True,layout='constrained')
    for dataset,color,offset,label in [('original_validation','#2468A0',-.12,'Original validation'),
                                        ('rolling','#237C67',.12,'Rolling-origin scoring')]:
        sub=data[(data.dataset==dataset)&(data.control=='no_msconv')].set_index('regime').loc[REGIMES]
        point=sub.delta_mse.to_numpy()*1000
        axes[0].errorbar(point,np.arange(len(REGIMES))+offset,
            xerr=np.vstack([point-sub.ci_low.to_numpy()*1000,sub.ci_high.to_numpy()*1000-point]),
            fmt='o',markersize=4,color=color,capsize=2,label=label)
    sub=data[(data.dataset=='rolling')&(data.control=='no_fft')].set_index('regime').loc[REGIMES]
    point=sub.delta_mse.to_numpy()*1000
    axes[1].errorbar(point,np.arange(len(REGIMES)),
        xerr=np.vstack([point-sub.ci_low.to_numpy()*1000,sub.ci_high.to_numpy()*1000-point]),
        fmt='o',markersize=4,color='#B95B19',capsize=2)
    axes[0].set_yticks(np.arange(len(REGIMES)),LABELS,fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_title('(a) MSConv − no MSConv',fontsize=10)
    axes[1].set_title('(b) MSConv − FFT-disabled head',fontsize=10)
    axes[0].legend(frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(0,-.34))
    for ax in axes:
        ax.axvline(0,color='#555555',lw=1)
        ax.grid(axis='y',alpha=.17)
        ax.set_axisbelow(True)
        ax.set_xlabel('MSE difference × 1,000\n← favors MSConv',fontsize=8)
        ax.tick_params(axis='x',labelsize=8)
    fig.savefig(PAPER/'figures/msconv_regime_robustness.pdf')
    fig.savefig(HERE/'analysis/msconv_regime_robustness.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
