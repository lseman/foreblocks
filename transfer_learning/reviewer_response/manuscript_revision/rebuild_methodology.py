"""Regenerate Figure 3 from the workflow in access.tex, Sec. Transfer Learning.

Run: /tmp/transfer-paper-repro-env/bin/python reviewer_response/manuscript_revision/rebuild_methodology.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as PlotPath

FIG = Path(__file__).resolve().parents[2] / '6ac570d408c34c2766f0409c/figures'
BLUE, TEAL, AMBER = '#346A9A', '#238375', '#AF7132'
INK, MUTED = '#243747', '#60717F'
plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'svg.fonttype':'none'})


def methodology():
    fig, ax = plt.subplots(figsize=(11.8, 9.6))
    ax.set(xlim=(0,16), ylim=(0,13))
    ax.axis('off')

    def panel(x,y,w,h,edge,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle='round,pad=.02,rounding_size=.16',
            facecolor=fill,edgecolor=edge,linewidth=1.05,zorder=0))

    def box(x,y,w,h,title,detail,color):
        panel(x-w/2,y-h/2,w,h,color,{BLUE:'#F1F6FB',TEAL:'#F0F8F5',AMBER:'#FCF7EF'}[color])
        ax.text(x,y+h/2-.30,title,ha='center',va='center',fontsize=10.5,weight='bold',color=color)
        ax.text(x,y-.20,detail,ha='center',va='center',fontsize=9,
                linespacing=1.6,color=INK)

    def arrow(points,color=MUTED,dashed=False):
        path=PlotPath(points,[PlotPath.MOVETO]+[PlotPath.LINETO]*(len(points)-1))
        ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=12,
            linewidth=1.4,color=color,linestyle=(0,(4,3)) if dashed else '-',zorder=2))

    # Open flowchart: central spine, paired analyses, then mother/child split.
    # Slim stage markers retain grouping without enclosing the workflow in rows.
    def stage(y0, y1, label, color):
        ax.plot([.42,.42],[y0,y1],color=color,linewidth=3,solid_capstyle='round',alpha=.35)
        ax.text(.13,(y0+y1)/2,label,rotation=90,ha='center',va='center',
                fontsize=8.5,weight='bold',color=color)

    stage(7.35,12.55,'DISCOVERY',BLUE)
    stage(3.65,6.85,'TOPOLOGY',TEAL)
    stage(.75,3.12,'TRAINING & TRANSFER',AMBER)
    box(8,12.25,6.6,1.02,'Reservoir useful-volume records',
        'N reservoirs · val_volumeutil',BLUE)
    box(8,10.65,8.1,1.35,'Graph-input preprocessing',
        'Hourly alignment · shared timestamps · drop 23 / 00\n'
        'SG smoothing · window 49 · polynomial order 3',BLUE)
    arrow([(8,11.72),(8,11.35)])

    box(4.3,8.43,5.8,1.45,'Cross-correlation',
        r'All pairs · lag range $[-300,300]$'+'\n'+
        r'Correlation strength $w_{ij}=|\rho_{ij}(\tau^*_{ij})|$',BLUE)
    box(12,8.43,5.8,1.45,'Granger causality testing',
        'Lag orders 1–48 · retain minimum p per pair\nBH-adjusted pair minima · q ≤ 0.01',BLUE)
    arrow([(8,9.95),(8,9.58),(4.3,9.58),(4.3,9.18)])
    arrow([(7.23,8.43),(9.07,8.43)],BLUE)
    ax.text(8.15,8.69,'Top-10 pairs',ha='center',fontsize=8.5,color=BLUE)

    box(8,6.16,8.0,1.3,'Construct the directed weighted graph',
        r'$q_{ij}\leq0.01$ · top 500 links · $w_{ij}\geq0.12$'+'\n'+
        r'Weight each retained edge by $w_{ij}$',TEAL)
    arrow([(4.3,7.68),(4.3,7.23),(6,7.23),(6,6.84)],BLUE)
    arrow([(12,7.68),(12,7.23),(10,7.23),(10,6.84)],BLUE)
    ax.text(4.05,7.13,'Edge weights',ha='right',fontsize=8.5,color=MUTED)
    ax.text(12.25,7.13,'Significant directions',ha='left',fontsize=8.5,color=MUTED)

    box(8,4.35,8.0,1.3,'Select the mother reservoir',
        'Group 1: maximum weighted out-strength\n'
        'Group 2: second hybrid-ranked mother',TEAL)
    arrow([(8,5.48),(8,5.03)],TEAL)

    box(4.3,1.91,5.8,1.63,'Train the forecasting model',
        'Mother reservoir series\nMinimize forecasting MSE\n'+
        r'Learn base parameters $\theta^*$',AMBER)
    box(12,1.91,5.8,1.63,'Fine-tune the child models',
        'Each child reservoir series\n'+r'Initialize with mother weights $\theta^*$'+'\n'+
        r'Learn child-specific parameters $\theta_c$',AMBER)
    arrow([(8,3.67),(8,3.22),(4.3,3.22),(4.3,2.76)],TEAL)
    arrow([(8,3.22),(12,3.22),(12,2.76)],TEAL)
    ax.text(4.3,3.43,'Mother series',ha='center',fontsize=8.5,color=TEAL)
    ax.text(12,3.43,'Child series',ha='center',fontsize=8.5,color=TEAL)
    arrow([(7.23,1.91),(9.07,1.91)],AMBER,True)
    ax.text(8.15,2.18,r'$\theta^*$',ha='center',fontsize=11,color=AMBER)
    ax.text(8,.73,'Forecasting lookback: 50 samples    ·    Forecast horizon: 5 samples',
            ha='center',fontsize=9,color=MUTED)
    ax.text(8,.25,'Solid arrows: data / workflow     ·     Dashed arrow: parameter transfer',
            ha='center',fontsize=8.5,color=MUTED)
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.015)
    for ext in ('pdf','svg'):
        path = FIG/f'methodology_flowchart_v2.{ext}'
        fig.savefig(path)
        if ext == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    fig.savefig(FIG/'methodology_flowchart_v2.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    methodology()
