"""Insert the frozen Manso case and update claims from both transfer groups."""
from pathlib import Path
import csv
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT/'6ac570d408c34c2766f0409c'


def main():
    path = PAPER/'access.tex'
    text = path.read_text()
    if r'\label{tab:manso-transfer}' in text:
        raise RuntimeError('Second case is already present')
    archive = HERE/'manuscript_before'
    archive.mkdir(exist_ok=False)
    shutil.copy2(path, archive/'access.tex')
    shutil.copy2(ROOT/'reviewer_response/manuscript_revision/manuscript_only.pdf', archive/'manuscript_only.pdf')
    replacements = {
        'On three targets with three paired seeds, graph-source initialization reduces mean scoring MSE by 0.7--15.0\\% relative to scratch.':
        'Across six targets in two source groups with three paired seeds, graph-source initialization reduces mean scoring MSE by 0.7--37.9\\% relative to scratch.',
        'This analysis compares graph-source transfer, correlation-selected transfer and scratch training on three targets using the proposed model, with equal target-training budgets and separate checkpoint-selection and scoring intervals.':
        'This analysis compares graph-source transfer, correlation-selected transfer and scratch training on six targets in two source groups using the proposed model, with equal target-training budgets and separate checkpoint-selection and scoring intervals.',
        r'We compare three initialization strategies for the proposed model on {\'A}gua Vermelha, Barra Bonita, and Caconde: training from scratch, transfer from the graph-designated source Salto do Fac{\~a}o, and transfer from a correlation-selected source. All three strategies use the proposed forecaster.':
        r'We evaluate two source groups: Salto do Fac{\~a}o to {\'A}gua Vermelha, Barra Bonita, and Caconde; and Manso to Jurumirim, Funil, and Capivara. Each group compares scratch training, graph-source transfer, and transfer from a target-specific correlation-selected source using the proposed forecaster.',
        r'\subsubsection{Source Selection and Training Protocol}':
        r'\subsubsection{Salto do Fac{\~a}o Group and Shared Training Protocol}',
        r'\subsubsection{Accuracy and Training Cost}':
        r'\subsubsection{Salto do Fac{\~a}o Results}',
        'all 95\\% intervals for graph-minus-scratch and graph-minus-correlation MSE include zero.':
        'all 95\\% intervals for graph-minus-scratch and graph-minus-correlation MSE in the Salto do Fac{\\~a}o group include zero.',
        'on the three transfer targets for scratch, graph-source initialization, and correlation-source initialization.':
        'on the three Salto do Fac{\\~a}o-group targets for scratch, graph-source initialization, and correlation-source initialization.',
    }
    for before, after in replacements.items():
        if text.count(before)!=1:
            raise ValueError(f'Expected one replacement: {before}')
        text = text.replace(before,after)
    rows = list(csv.DictReader((HERE/'analysis/summary.csv').open()))
    lines = []
    sources = {'JURUMIRIM':'Furnas', 'FUNIL':r"{\'A}gua Vermelha", 'CAPIVARA':'Chavantes'}
    for target in ['JURUMIRIM','FUNIL','CAPIVARA']:
        scores = {r['arm']:r for r in rows if r['target']==target}
        best = min(scores,key=lambda a:float(scores[a]['mse']))
        values = []
        for arm in ['scratch','graph','correlation']:
            value = f"{1000*float(scores[arm]['mse']):.4f}"
            if arm==best: value=r'\mathbf{'+value+'}'
            values.append('$'+value+r'\pm'+f"{1000*float(scores[arm]['mse_std']):.4f}"+'$')
        lines.append(' & '.join([target.title(),sources[target]]+values)+r' \\')
    addition = r'''
\subsubsection{Manso Group}

\begin{revisionblock}
For the second case, Manso and the three highest-weight children---Jurumirim, Funil, and Capivara---are fixed before forecasting evaluation. Manso is the second-ranked source under the graph score $d_{\mathrm{out}}+5s_{\mathrm{out}}$, where $d_{\mathrm{out}}$ is out-degree and $s_{\mathrm{out}}$ is weighted out-strength. This ranking retains significant Granger links with $q\leq0.01$, caps the global edge list at 500 by significance, and requires absolute lag-optimized correlation at least 0.12. The graph-fitting interval is undocumented. This source rule differs from the maximum-out-strength rule for the first group; neither group is selected by its forecasting errors.

The model, chronological boundaries, three paired seeds, optimizer, epoch budgets, checkpoint selection, and scoring protocol are identical to those of the first group. Correlation selection excludes the three Manso-group targets and uses the same training-prefix criterion, yielding Furnas, {\'A}gua Vermelha, and Chavantes as the respective sources. These groups share the saved dataset: Jurumirim is a correlation source in the first group, and {\'A}gua Vermelha is a target there and a source here. They do not constitute independent external validation.

Table~\ref{tab:manso-transfer} reports all three targets. Manso transfer reduces mean MSE relative to scratch by 9.3\%, 18.3\%, and 37.9\% on Jurumirim, Funil, and Capivara, respectively, with 3/3 paired seed wins for each target. Correlation-selected transfer also beats scratch in every paired run. It has slightly lower mean MSE on Jurumirim and Funil; Manso transfer has lower mean MSE on Capivara.
\end{revisionblock}

\begin{table*}[!t]
\centering
\caption{Manso-group transfer comparison: scoring MSE ($\times10^{-3}$), mean $\pm$ sample standard deviation over three paired seeds, each with 1,399 origins and five leads on the saved-array scale. Bold indicates the lowest unrounded mean per row. Graph transfer uses Manso for all targets.}
\label{tab:manso-transfer}
\small
\begin{tabular}{llccc}
\toprule
Target & Correlation-selected source & Scratch & Graph transfer & Correlation transfer \\
\midrule
TABLE_ROWS
\bottomrule
\end{tabular}
\end{table*}

\begin{revisionblock}
Using the same paired block bootstrap with 2,000 draws, the 95\% graph-minus-scratch MSE intervals at block length 72 are $[-1.1963,0.1919]\times10^{-4}$ for Jurumirim, $[-8.6509,-2.0885]\times10^{-4}$ for Funil, and $[-7.4610,-0.2449]\times10^{-4}$ for Capivara. The intervals exclude zero for Funil and Capivara at all three block lengths (24, 72, and 168), whereas Jurumirim's intervals include zero. Every graph-minus-correlation interval includes zero. These per-target exploratory intervals use three seeds and are not adjusted for multiple comparisons.

Both transfer strategies reach the corresponding scratch run's best selection MSE in all nine target--seed pairs: graph transfer at epochs 4--15 and correlation transfer at epochs 4--12. Mean target-training times are 1.55, 1.50, and 1.50~s for scratch, graph transfer, and correlation transfer. With source pretraining amortized within each selector, these means are 1.55, 2.01, and 3.41~s, respectively. Thus, fewer target epochs to the scratch threshold do not establish lower total training cost.

Figure~\ref{fig:manso-transfer-forecasts} shows fifth-lead trajectories with the same seed and fixed detail interval as the first group. Each point uses the observed lookback at its own forecast origin.
\end{revisionblock}

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{figures/manso_transfer_forecasts.pdf}
\caption{Rolling fifth-lead forecasts for Jurumirim, Funil, and Capivara using scratch training, Manso-source transfer, and correlation-source transfer. All methods use the first declared paired seed (30100). Left: full scoring interval; right: first 168 scoring origins. Predictions align to observation index $o+4$ for origin $o$, without averaging across leads or seeds. Axes use observation indices and the saved-array scale.}
\label{fig:manso-transfer-forecasts}
\end{figure*}

'''.replace('TABLE_ROWS','\n'.join(lines))
    text = text.replace(r'\section{Conclusion} \label{sec6}',addition+r'\section{Conclusion} \label{sec6}')
    before = r'''With the full proposed model, graph-source initialization reduces mean scoring MSE relative to scratch on the three evaluated targets, with reductions of 10.9\%, 15.0\%, and 0.7\%. Correlation-selected transfer has lower mean MSE on Barra Bonita, while graph-source transfer has lower means on the other two targets. Dependence-aware intervals include zero. Transfer reaches the scratch selection-score threshold within fewer target epochs, but source pretraining adds cost. These results bound the claim to source-dependent transfer benefits under the stated protocol. Further evaluation requires verified calendar alignment, graph-fitting intervals, preprocessing provenance, and errors against observed water levels.'''
    after = r'''Graph-source initialization reduces mean scoring MSE relative to scratch on all six targets in the two evaluated groups. Reductions range from 0.7--15.0\% for the Salto do Fac{\~a}o group and 9.3--37.9\% for the Manso group. Graph-minus-scratch block-bootstrap intervals exclude zero for Funil and Capivara and include zero for the other four targets. The source rule with the lowest mean error depends on the target; all graph-minus-correlation intervals include zero. Both transfer strategies reach the scratch selection-score threshold within the target-training budget, but source pretraining increases total training cost. These within-dataset results support source-dependent transfer benefits under the stated protocol. Further evaluation requires independent data, verified calendar alignment, graph-fitting intervals, preprocessing provenance, and errors against observed water levels.'''
    if text.count(before)!=1: raise ValueError('Conclusion mismatch')
    text = text.replace(before,after)
    path.write_text(text)
    shutil.copy2(HERE/'forecast_figures/target_forecasts_seed30100.pdf',PAPER/'figures/manso_transfer_forecasts.pdf')


if __name__=='__main__':
    main()
