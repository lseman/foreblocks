"""Generate matched statistical-baseline tables and per-lead comparison figure."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]/'6ac570d408c34c2766f0409c'


def main():
    metrics=pd.read_csv(HERE/'analysis/metrics.csv',dtype={'lead':str})
    rows=[]
    for dataset,fold,label in [('original_validation','pooled','Original validation'),
                                ('rolling','fold1','Temporal fold 1'),
                                ('rolling','fold2','Temporal fold 2'),
                                ('rolling','fold3','Temporal fold 3'),
                                ('rolling','pooled','Temporal pooled')]:
        sub=metrics[(metrics.dataset==dataset)&(metrics.fold==fold)&
                    (metrics.regime=='all')&(metrics.lead=='all')].set_index('model')
        rows.append(f"{label} & {int(sub.loc['msconv','origins'])} & "+
                    ' & '.join(f"{sub.loc[key,'mse']:.6f}" for key in ['msconv','arima','direct_ar','persistence'])+r' \\')
    text=r'''% Generated from matched_statistical_baselines/analysis/metrics.csv.
\begin{revisionblock}
\subsection{\revision{Persistence Audit and Statistical Baselines}}
\label{sec:supp_statistical}

The persistence audit checks two independent array-index constructions. A window at origin $i$ contains observations $i,\ldots,i+49$ and targets $i+50,\ldots,i+54$; persistence repeats observation $i+49$. The stored targets match these indices, and ARIMA$(0,1,0)$ without drift reproduces persistence to numerical tolerance. No alignment or saved-array-scale discrepancy was found. Lag-one correlation in the saved Salto do Fac\~ao series is 0.999296. Persistence is also a standard random-walk forecasting reference~\cite{otextsSimpleForecasts}. The complementary persistence-error regime is defined to contain small persistence errors; its ranking must be distinguished from all-origin performance.

ARIMA and direct autoregressive baselines use the same training observations, 50-observation inference histories, five-step horizon and selection/scoring origins as the neural comparisons. ARIMA orders are selected from $p\in\{0,1,2,4\}$, $d\in\{0,1\}$ and $q\in\{0,1\}$. Undifferenced models include a constant, differenced models omit drift, and an additional ARIMA$(0,1,0)$ with drift gives 17 candidates. Parameters and normalization statistics are fitted only on training observations. At each origin, the fixed parameters filter that origin's 50-observation lookback before issuing five forecasts~\cite{statsmodelsArimaFilter}. Maximum-likelihood fitting uses 200 iterations with a fixed 500-iteration retry; random-walk parameters use conditional closed-form estimates. Five of 68 candidate fits remain nonconverged and are excluded from selection, with all failures retained. No scoring-origin refit is performed.

Direct autoregression fits five separate linear forecast outputs with lag counts $\{1,6,12,24,50\}$ and ridge penalties $\{0,0.001,0.1,10\}$, using training-fitted feature centering/scaling and intercepts. Each family's candidate is selected by minimum selection-segment MSE. In the original 80/20 experiment, this segment is the same inspected validation interval used for neural checkpoint selection; those scores are tuning comparisons. In the temporal experiment, selection precedes separate scoring as in Table~\ref{tab:regime_folds}. Candidate counts and fitting procedures differ from neural training; this is a comparison matched in observations, inference history and selection roles, not a claim of identical tuning compute.

The original validation selects ARIMA$(1,0,1)$ and direct AR with one lag and penalty 0.001. Temporal folds 1--3 select ARIMA$(2,0,0)$, $(4,0,0)$ and $(2,0,0)$, respectively; the direct AR uses 50 lags with zero penalty in each fold. Table~\ref{tab:supp_statistical} retains all selected baselines. Across the temporal scoring origins, proposed-model MSE is 10.6\% lower than ARIMA and 40.4\% lower than persistence; the direct AR has lower MSE than the proposed model. ARIMA and direct AR also have lower pooled MAE (0.019925 and 0.018546) than the proposed model (0.029503), showing metric-dependent ranking.

\begin{table}[!ht]
\centering
\color{blue}
\caption{\revision{Matched statistical-baseline MSE on all scoring origins. Original validation is also used for candidate/checkpoint selection; temporal scoring is separate. Neural scores average individual model losses across ten seeds, while classical predictions are deterministic.}}
\label{tab:supp_statistical}
\begin{tabular}{lrrrrr}
\toprule
Evaluation & Origins & Proposed & ARIMA & Direct AR & Persistence \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!ht]
\centering
\includegraphics[width=.95\linewidth]{figures/statistical_baseline_comparison.pdf}
\caption{\revision{Forecast-lead MSE for the proposed model, selected ARIMA, selected direct autoregression and persistence on (a) the original validation origins and (b) the pooled temporal scoring origins. Neural losses are averaged over separately scored models; no forecasts are ensembled. The same origins, 50-observation inference history and saved-array scale are used within each panel. Rankings depend on forecast lead and evaluation segment.}}
\label{fig:supp_statistical}
\end{figure}

Paired seed/origin-block uncertainty is recomputed for all three statistical references, carrying all leads and the fixed regime masks. With 72-origin blocks, original-validation proposed-minus-ARIMA MSE has 95\% interval $[-0.001174,0.001245]$; the temporal pooled interval is $[-0.003401,0.001055]$. These include zero, so the point differences do not establish a resolved ARIMA advantage or disadvantage. Complete lead/regime scores, 24/72/168-origin intervals, fitted coefficients, 68 ARIMA candidate fits and 80 direct-AR candidate fits are retained in the experiment artifacts. Saved-data provenance and earlier-development limitations remain unchanged.
\end{revisionblock}
'''
    (PAPER/'supplementary_statistical_results.tex').write_text(text)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
    for ax,dataset,title in zip(axes,['original_validation','rolling'],
                                 ['(a) Original validation','(b) Temporal scoring']):
        sub=metrics[(metrics.dataset==dataset)&(metrics.fold=='pooled')&(metrics.regime=='all')]
        sub=sub[sub.lead.isin(['1','2','3','4','5'])].copy()
        sub['lead']=sub.lead.astype(int)
        for model,color,label,style in [('msconv','#2468A0','Proposed','-'),
            ('arima','#237C67','ARIMA','-'),('direct_ar','#B95B19','Direct AR','-'),
            ('persistence','#687680','Persistence','--')]:
            values=sub[sub.model==model].sort_values('lead')
            ax.plot(values.lead,values.mse,color=color,label=label,ls=style,marker='o',ms=3)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Forecast lead')
        ax.set_xticks(range(1,6))
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean squared error (saved-array scale)')
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(PAPER/'figures/statistical_baseline_comparison.pdf')
    fig.savefig(HERE/'analysis/statistical_baseline_comparison.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
