"""Rebuild vector architecture, anchored ablation and structural sensitivity.

Usage: /tmp/transfer-paper-repro-env/bin/python reviewer_response/manuscript_revision/rebuild_figures.py
All plotted observations are exported beside the manuscript figures.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "6ac570d408c34c2766f0409c"
FIG = PAPER / "figures"
RUN = ROOT / "reviewer_response/single_model_goal"
BLUE, ORANGE, GREEN, GREY = "#2468A0", "#B95B19", "#237C67", "#52616B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})


def architecture():
    fig, ax = plt.subplots(figsize=(10.2, 10))
    ax.set(xlim=(0, 12), ylim=(0, 13))
    ax.axis("off")
    def box(x, y, w, h, title, detail="", color=BLUE, size=11):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                     boxstyle="round,pad=0.05,rounding_size=0.12",
                     linewidth=1.3, edgecolor=color, facecolor=color+"0D"))
        ax.text(x, y + (h/2-.20 if detail else 0), title, ha="center", va="center",
                fontsize=size, fontweight="bold", color=color)
        if detail:
            ax.text(x, y-.18, detail, ha="center", va="center", fontsize=9.3,
                    linespacing=1.5, color="#26333D")
    def arrow(points, color=GREY, dashed=False):
        for i, (a,b) in enumerate(zip(points, points[1:])):
            ax.add_patch(FancyArrowPatch(a,b, arrowstyle="-|>" if i==len(points)-2 else "-",
                         mutation_scale=11, linewidth=1.3, color=color,
                         linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    box(6,12.55,5.7,.55,"Hourly upstream-level lookback",r"$\mathbf{X}\in\mathbb{R}^{B\times50\times1}$")
    box(6,11.6,7.1,.72,"Reversible instance normalization",
        r"$\mathbf{V}=\gamma(\mathbf{X}-\mu)/\sigma+\beta$; retain $\mu,\sigma,\gamma,\beta$")
    box(6,10.6,7.1,.72,"Last-observation centering",
        r"Store $a=V_{L}$; pass $\mathbf{U}=\mathbf{V}-a$",color=ORANGE)
    for ya,yb in [(12.23,12.01),(11.19,11.01),(10.19,9.88)]:
        arrow([(6,ya),(6,yb)])
    # Detailed head with explicit three-path sum.
    ax.add_patch(FancyBboxPatch((1.5,7.35),9,2.5,boxstyle="round,pad=0.03,rounding_size=.15",
                 facecolor="#FFF9F2",edgecolor=ORANGE,linewidth=1.4))
    ax.text(6,9.65,"Spectral multiscale pyramid head",ha="center",weight="bold",color=ORANGE,fontsize=12)
    box(4.2,8.65,4.8,1.3,"Pyramid + spectral filtering",
        "AvgPool ÷2: 50 → 25 → 12 → 6 → 3\nPer scale: rFFT → complex mask → irFFT\nCoarse → fine: linear upsample, DW 1×1 + GELU",color=ORANGE,size=10)
    box(8.45,8.65,3.1,1.3,"Channel mixer",
        "Feature LayerNorm\nLinear 1 → 4 → 1, GELU\nResidual: C = U + MLP(LN(U))",color=ORANGE,size=10)
    ax.text(6,7.65,r"$\mathbf{P}=\mathbf{U}+\mathbf{M}+\mathbf{C}$   •   shape $B\times50\times1$",
            ha="center",fontsize=10.5,color=ORANGE)
    # Split the head output into encoder patches and decoder known/future features.
    arrow([(6,7.32),(6,7.05),(3.65,7.05),(3.65,6.85)])
    arrow([(6,7.05),(8.4,7.05),(8.4,6.85)])
    box(3.65,6.35,4.4,.9,"Overlapping patch embedding",
        "Length 16 / stride 8; right padding\n6 tokens × width 256",color="#66509E")
    box(8.4,6.35,4.4,.9,"Decoder input projection",
        "Last 2 head-output observations + 5 zeros\nPointwise projection to width 256",color=GREEN)
    box(3.65,5.22,4.4,.65,"Sinusoidal input positions",color="#66509E",size=10)
    box(8.4,5.22,4.4,.65,"Sinusoidal input positions",color=GREEN,size=10)
    arrow([(3.65,5.85),(3.65,5.6)])
    arrow([(8.4,5.85),(8.4,5.6)])
    box(3.65,3.95,4.4,1.45,"Transformer encoder ×1",
        "Standard self-attention; 4 heads; RoPE\nPre-RMSNorm; SwiGLU FFN width 256\nStandard residuals; dropout 0.1",color=BLUE)
    box(8.4,3.95,4.4,1.45,"Transformer decoder ×1",
        "Causal self-attention + cross-attention\n4 heads; RoPE; pre-RMSNorm\nSwiGLU FFN width 256; dropout 0.1",color=GREEN)
    arrow([(3.65,4.85),(3.65,4.73)])
    arrow([(8.4,4.85),(8.4,4.73)])
    arrow([(5.9,4.05),(6.15,4.05)],BLUE)
    ax.text(6.03,4.3,"K,V",ha="center",fontsize=8.5,color=BLUE)
    ax.text(3.65,3.0,"Memory: B × 6 × 256",ha="center",fontsize=9,color=BLUE)
    box(8.4,2.57,4.4,.7,"Output projection: last 5 positions",
        r"Linear 256 → 1; residual forecast $\hat{\mathbf{D}}$",color=GREEN,size=10)
    arrow([(8.4,3.17),(8.4,2.98)])
    box(6,1.6,7.1,.65,"Restore last-observation reference",
        r"$\hat{\mathbf{V}}=\hat{\mathbf{D}}+a$",color=ORANGE)
    arrow([(8.4,2.17),(8.4,2.05),(6,2.05),(6,1.98)])
    box(6,.55,7.1,.8,"Inverse RevIN → level forecast",
        r"$\hat{\mathbf{Y}}=[(\hat{\mathbf{V}}-\beta)/(\gamma+10^{-12})]\sigma+\mu$   •   $B\times5\times1$")
    arrow([(6,1.22),(6,1.0)])
    arrow([(9.6,10.6),(11.3,10.6),(11.3,1.6),(9.6,1.6)],ORANGE,True)
    ax.text(11.5,6.2,"Stored reference a",rotation=90,ha="center",va="center",color=ORANGE,fontsize=10)
    arrow([(2.4,11.6),(.65,11.6),(.65,.55),(2.4,.55)],BLUE,True)
    ax.text(.35,6.2,"Stored normalization context",rotation=90,ha="center",va="center",color=BLUE,fontsize=10)
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
    fig.savefig(FIG/"transformer_arch_v4.pdf")
    fig.savefig(FIG/"transformer_arch_v4.svg")
    fig.savefig(FIG/"transformer_arch_v4_preview.png",dpi=140)
    plt.close(fig)


def load_data():
    manifest = json.loads((RUN/"revised_ablation_run1/manifest.json").read_text())
    assert manifest['status']=='complete'
    old = pd.read_csv(RUN/"anchor_run1/combined_paired.csv")
    rows = []
    for _,r in old.iterrows():
        for col,key in [('anchor_msconv','full'),('anchor_no_msconv','no_msconv'),('baseline','no_anchor')]:
            source = RUN/f"anchor_run1/{r.phase}_{col}_{int(r.seed)}.npz"
            rows.append(dict(configuration=key, seed=int(r.seed), mse=float(r[col]),
                             source=str(source.relative_to(ROOT))))
    for line in (RUN/"revised_ablation_run1/runs.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r['configuration']=='reference_replay':
            continue
        key,seed = r['configuration'],r['seed']
        source=RUN/f"revised_ablation_run1/{key}_{seed}.npz"
        rows.append(dict(configuration=key,seed=seed,mse=r['best_validation_mse'],
                         source=str(source.relative_to(ROOT))))
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(['configuration','seed']).any()
    old_runs=pd.read_csv(RUN/'anchor_run1/metrics.csv')
    old_hashes=old_runs[old_runs.configuration=='anchor_msconv'].set_index('seed').backbone_initial_sha256
    reference_targets=None
    for line in (RUN/'revised_ablation_run1/runs.jsonl').read_text().splitlines():
        row=json.loads(line)
        assert row['backbone_initial_sha256']==old_hashes.loc[row['seed']]
    for _,r in frame.iterrows():
        with np.load(ROOT/r.source) as data:
            assert data['predictions'].shape==data['targets'].shape==(1392,5,1)
            assert np.isfinite(data['predictions']).all()
            if reference_targets is None:
                reference_targets=data['targets'].copy()
            else:
                np.testing.assert_array_equal(data['targets'],reference_targets)
            value=np.mean((data['predictions'][4:]-data['targets'][4:])**2)
        np.testing.assert_allclose(value,r.mse,rtol=1e-5,atol=1e-8)
    frame.to_csv(FIG/"revised_model_observations.csv",index=False)
    summary=frame.groupby('configuration').mse.agg(['mean','std','count'])
    assert (summary['count']==10).all()
    summary.to_csv(FIG/"revised_model_summary.csv")
    provenance=dict(protocol=manifest,
        observations_sha256=hashlib.sha256((FIG/'revised_model_observations.csv').read_bytes()).hexdigest(),
        source_hashes={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in frame.source},
        original_controls='single_model_goal/anchor_run1: confirmation and audit only',
        all_mse_recomputed_from_predictions=True,
        matched_backbone_hashes_and_targets_verified=True,
        uncertainty='Boxplots and points summarize training seeds; not confidence intervals over independent time series')
    (FIG/'revised_model_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return frame,summary


def draw_boxes(ax,frame,keys,labels,colors,point_size=23):
    values=[frame.loc[frame.configuration==key,'mse'].to_numpy() for key in keys]
    bp=ax.boxplot(values,patch_artist=True,widths=.48,showfliers=False,
                  medianprops=dict(color='#182833',linewidth=1.5),
                  whiskerprops=dict(color=GREY),capprops=dict(color=GREY))
    for patch,color in zip(bp['boxes'],colors):
        patch.set(facecolor=color+'28',edgecolor=color,linewidth=1.3)
    # Fixed offsets preserve seed ordering; all observations including outliers appear.
    offsets=np.linspace(-.12,.12,10)
    for i,(v,color) in enumerate(zip(values,colors),1):
        ax.scatter(i+offsets,v,s=point_size,color=color,zorder=3,edgecolor='white',linewidth=.35)
    ax.set_xticks(range(1,len(keys)+1),labels)
    ax.set_ylabel('Validation MSE (saved-array scale)')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)


def result_figures(frame):
    fig,ax=plt.subplots(figsize=(3.5,2.7),layout='constrained')
    draw_boxes(ax,frame,['full','no_msconv','no_revin','no_anchor'],
               ['Proposed','No\nMSConv','No\nRevIN','No\ncentering'],[BLUE,GREEN,ORANGE,GREY],point_size=14)
    ax.tick_params(labelsize=8)
    ax.set_ylabel('Validation MSE (saved-array scale)',fontsize=8)
    fig.savefig(FIG/'revised_ablation_boxplot.pdf')
    fig.savefig(FIG/'revised_ablation_boxplot_preview.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),sharey=True,layout='constrained')
    for mixer,ax in enumerate(axes):
        keys=[f'scales{s}_mixer{mixer}' if (s,mixer)!=(5,1) else 'full' for s in (3,4,5)]
        draw_boxes(ax,frame,keys,['3','4','5'],[BLUE]*3 if mixer else [GREEN]*3)
        ax.set_title(f'({chr(97+mixer)}) Channel mixer '+('enabled' if mixer else 'disabled'),fontsize=10)
        ax.set_xlabel('Number of pyramid scales')
    axes[1].set_ylabel('')
    fig.savefig(FIG/'revised_msconv_sensitivity.pdf')
    fig.savefig(FIG/'revised_msconv_sensitivity_preview.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    architecture()
    frame,summary=load_data()
    result_figures(frame)
    print(summary.to_string())
