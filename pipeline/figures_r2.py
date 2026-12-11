"""R2 figures. Reviewer 3: cross-climate matrix of the Mexico City designs redrawn at full page width with larger labels,
with the directly optimised robust (mechanically cooled) design added (figures/fig7_matrix.pdf). Reviewer 4: convergence
of the NSGA-II searches (figures/figA1_convergence.pdf)."""
import sys;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
SC=['ssp126','ssp245','ssp370','ssp585'];SL=dict(ssp126='SSP1-2.6',ssp245='SSP2-4.5',ssp370='SSP3-7.0',ssp585='SSP5-8.5')
CLS=['current_2022']+[f'{s}_{y}' for y in (2050,2080) for s in SC]
XL=['Base']+[f'SSP\n{SL[s][3:]}\n{y}' for y in (2050,2080) for s in SC]
RC={'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':8,'ytick.labelsize':8,'axes.edgecolor':'#8a8984',
    'axes.labelcolor':'#3a3a38','xtick.color':'#3a3a38','ytick.color':'#3a3a38','savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42}
def matrix_fig(rc=True):
    if rc: plt.rcParams.update(RC)
    x=pd.read_csv('work/cross_econ.csv');rd=pd.read_csv('work/robust_direct.csv')
    p=x[x.city=='CDMX'].pivot(index='design',columns='clim',values='discomfort')
    p.loc['direct']=rd[(rd.city=='CDMX')&(rd.lab=='direct_max')].set_index('clim').discomfort
    order=['asbuilt']+CLS+['robust','direct'];P=p.loc[order,CLS].values
    yl=['As built','Base climate']+[f'{SL[s]} {y}' for y in (2050,2080) for s in SC]+['Robust (regret)','Robust (direct)']
    cm=LinearSegmentedColormap.from_list('d',['#1c5cab','#86b6ef','#f0efec','#f2a98c','#b83c10'])
    fig,ax=plt.subplots(figsize=(6.0,5.2))
    im=ax.imshow(P,cmap=cm,norm=TwoSlopeNorm(vcenter=195,vmin=0,vmax=720),aspect='auto')
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v=P[i,j];ax.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=9,color='#ffffff' if (v>450 or v<40) else '#0b0b0b',fontweight='bold' if v>195 else 'normal')
    for k in range(9): ax.add_patch(plt.Rectangle((k-.5,k+.5),1,1,fill=False,ec='#0b0b0b',lw=1.2))
    ax.axhline(10.5,color='#ffffff',lw=2.5);ax.axhline(0.5,color='#ffffff',lw=2.5)
    ax.set_xticks(range(9),XL);ax.set_yticks(range(len(order)),yl);ax.tick_params(length=0)
    ax.set_xlabel('Climate in which the design is simulated');ax.set_ylabel('Design (climate it was optimised for)')
    for s in ax.spines.values(): s.set_visible(False)
    cb=fig.colorbar(im,ax=ax,location='top',fraction=0.03,pad=0.02,aspect=45,ticks=[0,100,195,400,700]);cb.ax.tick_params(labelsize=8,length=2)
    cb.set_label('Thermal discomfort (h); limit 195 h',fontsize=9);cb.outline.set_visible(False)
    return fig,P
def convergence_fig(rc=True):
    """Appendix figure: hypervolume of the predicted compliant front in normalised cost and carbon, per generation,
    relative to its value at generation 100, for the 36 searches (work/conv_r2.csv)."""
    if rc: plt.rcParams.update({**RC,'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False})
    c=pd.read_csv('work/conv_r2.csv');N=dict(CDMX='Mexico City',GDL='Guadalajara',CUE='Cuernavaca',HMO='Hermosillo')
    fig,axs=plt.subplots(1,4,figsize=(6.1,2.1),sharey=True)
    for ax,cc in zip(axs,['CDMX','GDL','CUE','HMO']):
        g=c[c.city==cc];M=[]
        for k,q in g.groupby('clim'):
            v=q.hv.values/q.hv.values[-1]*100;M.append(v);ax.plot(q.gen,v,color='#9a9893',lw=0.6,alpha=0.8)
        ax.plot(np.arange(1,101),np.median(np.array(M),0),color='#1c5cab',lw=1.6)
        ax.set_title(N[cc],loc='left');ax.set_xlabel('Generation');ax.set_xlim(0,100);ax.set_ylim(0,112);ax.set_xticks([0,50,100])
        ax.axhline(100,color='#52514e',lw=0.6,ls='--')
    axs[0].set_ylabel('Hypervolume (% of\ngeneration 100)')
    fig.tight_layout(w_pad=0.6)
    return fig
if __name__=='__main__':
    fig,P=matrix_fig();fig.savefig('figures/fig7_matrix.pdf');plt.close(fig)
    fig=convergence_fig();fig.savefig('figures/figA1_convergence.pdf');plt.close(fig)
