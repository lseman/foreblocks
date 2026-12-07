"""Figure 1: schematic preprocessing, grounded in access.tex equations.
Signal traces are illustrative, not reservoir measurements.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

FIG=Path(__file__).resolve().parents[2]/'6ac570d408c34c2766f0409c/figures'
BLUE,TEAL,AMBER='#346A9A','#238375','#AF7132'
INK,MUTED='#243747','#60717F'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})


def preprocessing():
    fig,ax=plt.subplots(figsize=(12,6.2))
    ax.set(xlim=(0,16),ylim=(0,8))
    ax.axis('off')
    def panel(x,y,w,h,color,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.14',
                    edgecolor=color,facecolor=fill,linewidth=1.2))
    def arrow(a,b,color=MUTED,dashed=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,
                    linewidth=1.4,color=color,linestyle=(0,(4,3)) if dashed else '-'))
    centers=[1.95,5.95,9.95,13.95]
    colors=[BLUE,TEAL,AMBER,BLUE]
    fills=['#F1F6FB','#F0F8F5','#FCF7EF','#F1F6FB']
    titles=['Input series','SG smoothing','Window extraction','Model inputs & targets']
    subtitles=[r'Reservoir-specific samples',r'$W_{\mathrm{SG}}=48$ · order $p=3$',r'Lookback $L=50$ · horizon $H=5$',r'One reservoir variable per model']
    details=[['Useful-volume series','Drop clock hours 23 and 00','Retain sample-index order'],
             ['Default centered window','Boundary mode: interp','Polynomial order 3'],
             ['Unit-stride sliding windows','Targets follow each lookback','Lengths count retained samples'],
             ['50-sample input sequence','5-sample target sequence','Scores use saved-array scale']]
    for i,(x,c,fill,title,sub,lines) in enumerate(zip(centers,colors,fills,titles,subtitles,details),1):
        panel(x-1.65,3.25,3.3,4.05,c,fill)
        ax.text(x,7.67,f'0{i}',ha='center',fontsize=12,weight='bold',color=c)
        ax.text(x,6.89,title,ha='center',fontsize=10.2,weight='bold',color=c)
        ax.text(x,6.46,sub,ha='center',fontsize=9,color=INK)
        ax.text(x,3.98,'\n'.join(lines),ha='center',va='center',fontsize=9,
                linespacing=1.7,color=INK)
    for x in centers[:-1]:
        arrow((x+1.7,5.28),(x+2.28,5.28))
    # Deterministic schematic signals, deliberately without measurement axes.
    t=np.linspace(0,1,101)
    trend=.18+.56*t+.1*t*t
    smooth=.16*np.sin(5*np.pi*t)+trend
    raw=smooth+.055*np.sin(37*np.pi*t)+.035*np.cos(53*np.pi*t)
    residual=smooth-trend
    traces=[raw,smooth,smooth,smooth]
    for i,(x,c,v) in enumerate(zip(centers,colors,traces)):
        xx=x-1.33+2.66*t
        ax.plot(xx,4.89+v,color=c,lw=1.8)
        if i==1:
            ax.plot(xx,4.89+raw,color=c,alpha=.20,lw=.8,zorder=1)
        if i==3:
            ax.axvline(x, ymin=.60, ymax=.75, color=c, lw=.9, ls='--')
        if i==3:
            ax.plot([x-1.33,x+1.33],[5.39,5.39],color=c,alpha=.35,lw=.8,ls='--')
    ax.text(8,2.94,'Signal sketches are schematic; they are not measured reservoir data.',
            ha='center',fontsize=8.4,color=MUTED)
    panel(.3,.42,15.3,2.15,'#C8D3DC','#F8FAFC')
    ax.text(.62,2.17,'SAVITZKY–GOLAY SETTINGS',fontsize=10,weight='bold',color=INK)
    # Chronological fit/application distinction, without claims about entire-pipeline leakage.
    panel(.65,1.05,4.25,.65,TEAL,'#E0F0E9')
    panel(5.04,1.05,3.15,.65,BLUE,'#E5EEF7')
    ax.text(2.775,1.38,'Forecasting export: window 48',ha='center',va='center',fontsize=9.5,color=TEAL,weight='bold')
    ax.text(6.615,1.38,'Graph analyzer: window 49',ha='center',va='center',fontsize=9.5,color=BLUE,weight='bold')
    ax.text(2.775,.75,r'Polynomial order 3',ha='center',fontsize=8.5,color=MUTED)
    ax.text(6.615,.75,r'Polynomial order 3',ha='center',fontsize=8.5,color=MUTED)
    ax.text(9,1.61,'Both implementations use boundary mode: interp.',fontsize=8.6,color=INK)
    ax.text(9,1.10,'The graph analyzer rounds its configured window up to 49.',fontsize=8.6,color=INK)
    ax.text(9,.66,'Forecasting uses the configured window length of 48.',fontsize=8.6,color=INK)
    fig.subplots_adjust(left=.005,right=.995,bottom=.01,top=.99)
    for ext in ('pdf','svg'):
        p=FIG/f'data_treatment_pipeline-2.{ext}'
        fig.savefig(p)
        if ext=='svg':
            p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    fig.savefig(FIG/'data_treatment_pipeline-2.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    preprocessing()
