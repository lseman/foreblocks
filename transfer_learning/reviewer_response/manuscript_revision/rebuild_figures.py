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
    """Publication vector diagram; explicit, separated encoder/decoder stacks."""
    fig, ax = plt.subplots(figsize=(11.8, 12.4))
    ax.set(xlim=(0, 16), ylim=(0, 17))
    ax.axis("off")
    ink, muted = "#243747", "#60717F"
    blue, teal, amber = "#346A9A", "#238375", "#AF7132"

    def panel(x, y, w, h, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.02,rounding_size=.18",
                     linewidth=1.1, edgecolor=color, facecolor=fill, zorder=0))

    def box(x, y, w, h, title, detail="", color=blue, fill="white", size=10.5):
        panel(x-w/2, y-h/2, w, h, color, fill)
        ax.text(x, y+(max(.17, h/2-.24) if detail else 0), title, ha="center", va="center",
                fontsize=size, weight="bold", color=color)
        if detail:
            ax.text(x, y-.20, detail, ha="center", va="center", fontsize=8.8,
                    linespacing=1.45, color=ink)

    def arrow(points, color=muted, dashed=False):
        from matplotlib.path import Path as MplPath
        path = MplPath(points, [MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>",
                     mutation_scale=11, linewidth=1.25, color=color,
                     linestyle=(0, (4, 3)) if dashed else "-", zorder=2))

    box(8,16.5,8.7,.65,"Preprocessed useful-volume lookback",r"$\mathbf{X}\in\mathbb{R}^{B\times50\times1}$")
    box(8,15.45,10.6,.78,"Reversible instance normalization (RevIN)",
        r"$\mathbf{V}=\gamma(\mathbf{X}-\mu)/\sigma+\beta$",fill="#F2F6FA")
    box(8,14.35,10.6,.78,"Last-observation centering",
        r"$a=V_L$;  $\mathbf{U}=\mathbf{V}-a$",color=amber,fill="#FCF7EF")
    arrow([(8,16.16),(8,15.85)])
    arrow([(8,15.05),(8,14.75)])
    arrow([(8,13.95),(8,13.6)])

    panel(2.1,10.85,11.8,2.72,amber,"#FCF8F2")
    ax.text(8,13.22,"SPECTRAL MULTISCALE PYRAMID HEAD",ha="center",
            fontsize=11,weight="bold",color=amber)
    box(6,12.12,6.85,1.43,"Pyramid + spectral filtering",
        "AvgPool ÷2: 50 → 25 → 12 → 6 → 3\n"
        "Per scale: rFFT → complex mask → irFFT\n"
        "Coarse → fine: linear upsample, DW 1×1 + GELU",color=amber)
    box(11.65,12.12,3.65,1.43,"Channel mixer",
        "Feature LayerNorm\nLinear 1 → 4 → 1, GELU\nC = U + MLP(LN(U))",color=amber)
    ax.text(8,11.13,r"$\mathbf{P}=\mathbf{U}+\mathbf{M}+\mathbf{C}$    ·    $B\times50\times1$",
            ha="center",fontsize=10,color=amber)
    # Distinct branch containers and a generous memory-routing gutter.
    panel(1.9,3.02,5.0,7.08,blue,"#F1F6FB")
    panel(9.1,2.15,5.0,7.95,teal,"#F0F8F5")
    for x, label, color in [(4.4,"ENCODER",blue),(11.6,"DECODER",teal)]:
        ax.text(x,9.73,label,ha="center",fontsize=13,weight="bold",color=color)
    arrow([(8,10.83),(8,10.47),(4.4,10.47),(4.4,10.12)])
    arrow([(8,10.47),(11.6,10.47),(11.6,10.12)])
    arrow([(4.4,9.45),(4.4,9.27)])
    arrow([(11.6,9.45),(11.6,9.27)])
    box(4.4,8.78,4.35,.94,"Pointwise + patch embedding",
        "Linear 1 → 256 · length 16 / stride 8\nFlatten 4096 → 256 · 6 tokens",color=blue,size=10)
    box(11.6,8.78,4.35,.94,"Decoder input projection",
        "Last 2 observations of P + 5 zeros\nPointwise projection to width 256",color=teal,size=10)
    for x,color in [(4.4,blue),(11.6,teal)]:
        arrow([(x,8.29),(x,8.03)])
        box(x,7.75,4.35,.54,"Sinusoidal input positions",color=color,size=9.5)
        arrow([(x,7.46),(x,6.98)])
    # Layer outlines distinguish the repeated transformer unit from embedding.
    panel(2.17,3.75,4.46,3.22,blue,"#E5EEF7")
    panel(9.37,3.75,4.46,3.22,teal,"#E0F0E9")
    for x,color in [(4.4,blue),(11.6,teal)]:
        ax.text(x,6.68,"TRANSFORMER LAYER ×1",ha="center",fontsize=9,
                weight="bold",color=color)
    box(4.4,6.08,3.9,.66,"Self-attention","4 heads · RoPE",color=blue,size=10)
    box(4.4,4.45,3.9,.66,"SwiGLU feed-forward","SwiGLU hidden width 341",color=blue,size=10)
    arrow([(4.4,5.73),(4.4,5.6)],blue)
    arrow([(4.4,4.98),(4.4,4.8)],blue)
    ax.text(4.4,5.27,"Latent K/V 64 · output MLP 1024\nPre-RMSNorm · residuals\nDropout 0.1",ha="center",va="center",fontsize=8.5,color=muted)
    box(11.6,6.08,3.9,.66,"Causal self-attention","RoPE · prefix-only K/V",color=teal,size=10)
    box(11.6,5.16,3.9,.66,"Cross-attention","4 heads · latent K/V 64",color=teal,size=10)
    box(11.6,4.24,3.9,.66,"SwiGLU feed-forward","SwiGLU hidden width 341",color=teal,size=10)
    arrow([(11.6,5.73),(11.6,5.51)],teal)
    arrow([(11.6,4.81),(11.6,4.59)],teal)
    ax.text(11.6,3.45,"Final RMSNorm · residual dropout 0.1",ha="center",fontsize=8.3,color=teal)
    arrow([(4.4,4.1),(4.4,3.48)],blue)
    ax.text(4.4,3.24,"Final RMSNorm · memory B × 6 × 256",ha="center",fontsize=8,color=blue)
    arrow([(4.4,3.52),(7.78,3.52),(7.78,5.16),(9.62,5.16)],blue)
    ax.text(8.05,5.42,"K, V",ha="left",fontsize=10,weight="bold",color=blue)
    arrow([(11.6,3.89),(11.6,3.66),(14.45,3.66),(14.45,2.73),(13.8,2.73)],teal)
    box(11.6,2.73,4.35,.78,"Output projection",
        "Last 5 positions · Linear 256 → 1",color=teal,size=10)
    box(8,1.42,10.6,.72,"Restore last-observation reference",
        r"$\hat{\mathbf{V}}=\hat{\mathbf{D}}+a$",color=amber,fill="#FCF7EF")
    arrow([(11.6,2.32),(11.6,1.99),(8,1.99),(8,1.8)])
    box(8,.38,10.6,.72,"Inverse RevIN → preprocessed forecast",
        r"$\hat{\mathbf{Y}}=[(\hat{\mathbf{V}}-\beta)/(\gamma+10^{-12})]\sigma+\mu$    ·    $B\times5\times1$",
        fill="#F2F6FA")
    arrow([(8,1.04),(8,.77)])
    arrow([(2.67,15.45),(.75,15.45),(.75,.38),(2.67,.38)],blue,True)
    ax.text(.42,8,"Stored normalization context",rotation=90,ha="center",va="center",color=blue,fontsize=9)
    arrow([(13.33,14.35),(15.25,14.35),(15.25,1.42),(13.33,1.42)],amber,True)
    ax.text(15.59,8,"Stored reference a",rotation=90,ha="center",va="center",color=amber,fontsize=9)
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
    for suffix in ("pdf", "svg"):
        output = FIG/f"transformer_arch_v4.{suffix}"
        fig.savefig(output)
        if suffix == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines())+"\n")
    fig.savefig(FIG/"transformer_arch_v4_preview.png",dpi=160)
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
