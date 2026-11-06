"""Article figures and generated LaTeX tables. Run after results.py."""
import sys,json,pickle,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from surrogate import X,Yt,Yi
S='.';F='figures/';T='paper/tables/';os.makedirs(T,exist_ok=True)
R=json.load(open('work/results.json'));o=json.load(open('work/opt_verified.json'));x=pd.read_csv('work/cross_econ.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.labelcolor':'#3a3a38','xtick.color':'#52514e','ytick.color':'#52514e','axes.titlesize':8.5,'axes.titleweight':'bold','legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight','pdf.fonttype':42})
CO=dict(CDMX='#2a78d6',GDL='#eb6834',CUE='#1baf7a',HMO='#eda100');N=dict(CDMX='Mexico City',GDL='Guadalajara',CUE='Cuernavaca',HMO='Hermosillo');MK=dict(CDMX='o',GDL='s',CUE='^',HMO='D')
CITIES=['CDMX','GDL','CUE','HMO'];SC=['ssp126','ssp245','ssp370','ssp585'];SL=dict(ssp126='SSP1-2.6',ssp245='SSP2-4.5',ssp370='SSP3-7.0',ssp585='SSP5-8.5')
CLS=['current_2022']+[f'{s}_{y}' for y in (2050,2080) for s in SC];CLL=['Base']+[f'{SL[s][3:]}\n{y}' for y in (2050,2080) for s in SC]
grid=dict(color='#e6e5e0',lw=.6)
# climate
d=pd.DataFrame(R['deltas']);fig,axs=plt.subplots(1,2,figsize=(7.2,2.4),sharey=True)
for ax,y in zip(axs,(2050,2080)):
    for j,c in enumerate(CITIES):
        g=d[(d.city==c)&(d.year==y)].set_index('sc').loc[SC];ax.bar(np.arange(4)+(j-1.5)*.2,g.dT,.18,color=CO[c],label=N[c])
    ax.set_xticks(range(4),[SL[s] for s in SC]);ax.set_title(str(y));ax.yaxis.grid(True,**grid);ax.set_axisbelow(True)
axs[0].set_ylabel('Annual mean warming applied (°C)');axs[0].legend(ncol=1,loc='upper left');fig.savefig(F+'fig2_climate.pdf');plt.close()
# calibration
c=json.load(open('work/calib.json'));m=np.array(c['measured']);ss=np.array([r[1] for r in c['results'][:5]])
fig,ax=plt.subplots(figsize=(5.2,2.5));mo=np.arange(12);ax.fill_between(mo,ss.min(0),ss.max(0),color='#b7d3f6',lw=0,label='Five best parameter sets');ax.plot(mo,ss[0],color='#2a78d6',lw=2,label='Simulated (best set)');ax.plot(mo,m,color='#0b0b0b',lw=0,marker='o',ms=5,label='Monthly billed electricity')
ax.set_xticks(mo,list('JFMAMJJASOND'));ax.set_ylabel('Electricity (MWh/month)');ax.set_ylim(0,58);ax.yaxis.grid(True,**grid);ax.legend(loc='lower left',ncol=1);fig.savefig(F+'fig3_calibration.pdf');plt.close()
# as-built trajectories
fig,axs=plt.subplots(1,2,figsize=(7.2,2.5),sharey=True);E=R['ensemble']
for ax,y in zip(axs,(2050,2080)):
    for j,cc in enumerate(CITIES):
        v=[R['asbuilt'][cc][f'{s}_{y}']['dcool'] for s in SC];xs=np.arange(4)+(j-1.5)*.2;ax.bar(xs,v,.18,color=CO[cc],label=N[cc])
        if cc=='CDMX':
            lo=[E[f'{s}_{y}']['dmin'] for s in SC];hi=[E[f'{s}_{y}']['dmax'] for s in SC];ax.vlines(xs,lo,hi,color='#0b0b0b',lw=1.2)
    ax.set_xticks(range(4),[SL[s] for s in SC]);ax.set_title(str(y));ax.yaxis.grid(True,**grid);ax.set_axisbelow(True)
axs[0].set_ylabel('Change in annual cooling load (%)');axs[0].legend(loc='upper left');fig.savefig(F+'fig4_asbuilt.pdf');plt.close()
# surrogate
df=pd.read_csv('work/doe.csv');cl=pickle.load(open('work/clim.pkl','rb'));tid=set(json.load(open('work/test_ids.json')));M=pickle.load(open('work/models.pkl','rb'))
fig,axs=plt.subplots(1,4,figsize=(7.4,2.1))
def parity(ax,a,p,t,u,tx):
    ax.scatter(a,p,s=4,color='#2a78d6',alpha=.45,lw=0);l=[0,max(a.max(),p.max())*1.03];ax.plot(l,l,color='#52514e',lw=.8);ax.set_title(t);ax.set_xlabel('EnergyPlus '+u);ax.set_ylabel('Surrogate '+u);ax.set_aspect('equal');ax.text(.05,.9,tx,transform=ax.transAxes,fontsize=7)
SM=R['surrogate']
for mode in ['mech','nv']:
    dd=df[(df['mode']==mode)&df.idx.isin(tid)];XX=X(dd,cl);A=Yi(Yt(dd,mode),mode);P=Yi(np.mean([m.predict(XX) for m in M[mode]['ens']],0),mode)
    if mode=='mech':
        parity(axs[0],A[:,0]/1e3,P[:,0]/1e3,'Cooling, mechanical','(MWh)',f"CVRMSE {SM[mode]['hold_out']['cool_load']['cvrmse']:.1f}%");parity(axs[1],A[:,1],P[:,1],'Thermal disc., mechanical','(h)',f"CVRMSE {SM[mode]['hold_out']['discomfort']['cvrmse']:.0f}%")
    else: parity(axs[2],A[:,0],P[:,0],'Thermal disc., nat. vent.','(h)',f"CVRMSE {SM[mode]['hold_out']['discomfort']['cvrmse']:.1f}%")
for mode,col,l in (('mech','#2a78d6','Mechanical'),('nv','#eb6834','Natural vent.')):
    h=pd.read_csv(f'work/hpo_{mode}.csv');axs[3].plot(np.arange(1,len(h)+1),h.value.cummin(),color=col,lw=2,label=l)
axs[3].set_title('Tuning progress');axs[3].set_xlabel('Trial');axs[3].set_ylabel('Best CV error (std. units)');axs[3].legend();axs[3].set_ylim(0);axs[3].yaxis.grid(True,**grid)
fig.tight_layout(w_pad=.6);fig.savefig(F+'fig5_surrogate.pdf');plt.close()
# Pareto
op=json.load(open('work/opt.json'))['res'];fig,axs=plt.subplots(1,4,figsize=(7.4,2.5))
for ax,cc in zip(axs,CITIES):
    for k,col,l in (('current_2022','#2a78d6','Base-climate front'),('ssp585_2080','#eb6834','SSP5-8.5 2080 front')):
        Fm=np.array(op[cc]['pareto'][k]['F']);Fm=Fm[Fm[:,2]<=195];ax.scatter(Fm[:,0],Fm[:,1],s=6,color=col,alpha=.55,lw=0,label=l)
    g=x[(x.city==cc)&(x.clim=='ssp585_2080')]
    a=g[g.design=='asbuilt'].iloc[0];r=g[g.design=='robust'].iloc[0];ax.scatter(a.lcc/1e6,a.co2/1e6,marker='X',s=36,color='#0b0b0b',label='As built (EnergyPlus)',zorder=3);ax.scatter(r.lcc/1e6,r.co2/1e6,marker='D',s=26,color='#fcfcfb',edgecolor='#0b0b0b',lw=1.2,label='Robust (EnergyPlus)',zorder=3)
    ax.set_title(N[cc]);ax.set_xlabel('LCC (M USD)');ax.grid(True,**grid);ax.set_axisbelow(True)
axs[0].set_ylabel('Life-cycle carbon (kt CO$_2$e)');fig.tight_layout(rect=(0,.09,1,1));h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='lower center',markerscale=1.3);fig.savefig(F+'fig6_pareto.pdf');plt.close()
# matrix
cm=LinearSegmentedColormap.from_list('d',['#1c5cab','#86b6ef','#f0efec','#f2a98c','#b83c10'])
fig,axs=plt.subplots(2,2,figsize=(7.4,6.2))
ord_=['asbuilt']+CLS+['robust'];yl=['As built','Base opt.']+[f'{SL[s]} {y}' for y in (2050,2080) for s in SC]+['Robust']
for ax,cc in zip(axs.flat,CITIES):
    p=x[x.city==cc].pivot(index='design',columns='clim',values='discomfort').loc[ord_,CLS].values
    ax.imshow(p,cmap=cm,norm=TwoSlopeNorm(vcenter=195,vmin=0,vmax=720),aspect='auto')
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ax.text(j,i,f'{p[i,j]:.0f}',ha='center',va='center',fontsize=6.3,color='#fff' if p[i,j]>450 or p[i,j]<30 else '#0b0b0b',fontweight='bold' if p[i,j]>195 else 'normal')
    for k in range(9): ax.add_patch(plt.Rectangle((k-.5,k+.5),1,1,fill=False,ec='#0b0b0b',lw=1))
    ax.set_xticks(range(9),CLL,fontsize=6.3);ax.set_yticks(range(11),yl,fontsize=6.3);ax.set_title(N[cc]);ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout();fig.savefig(F+'fig7_matrix.pdf');plt.close()
# Sobol
s=pd.read_csv('work/sobol_indices.csv');V=['hvac','lpd','wwr','glazing','ach','setpoint','wall','orient'];VL=['HVAC','LPD','WWR','Glazing','Infiltr.','Setpoint','Wall','Orient.'];Ob=['lcc','carbon','discomfort'];OL=dict(lcc='LCC',carbon='Carbon',discomfort='Thermal discomfort')
cb=LinearSegmentedColormap.from_list('s',['#f7f9fc','#86b6ef','#104281'])
fig,axs=plt.subplots(1,2,figsize=(7.4,3.2))
for ax,sc,t in zip(axs,('current','ssp585'),('Base climate','SSP5-8.5 2080')):
    rows=[(cc,ob) for cc in CITIES for ob in Ob];p=np.array([[s[(s.city==cc)&(s.obj==ob)&(s.sc==sc)&(s['var']==v)].ST.iloc[0] for v in V] for cc,ob in rows]);p=np.clip(p,0,1)
    ax.imshow(p,cmap=cb,vmin=0,vmax=1,aspect='auto')
    for i in range(p.shape[0]):
        for j in range(p.shape[1]): ax.text(j,i,f'{p[i,j]:.2f}',ha='center',va='center',fontsize=6.3,color='#fff' if p[i,j]>.55 else '#0b0b0b')
    ax.set_xticks(range(8),VL,fontsize=6.5,rotation=40,ha='right');ax.set_yticks(range(12),[f'{N[a]}: {OL[b]}' for a,b in rows],fontsize=6.5);ax.set_title(t);ax.tick_params(length=0)
    for q in ax.spines.values(): q.set_visible(False)
fig.tight_layout();fig.savefig(F+'fig8_sobol.pdf');plt.close()
# tables
HV=dict(chiller='Chiller',gshp='GSHP',nv='Nat. vent.');WL=dict(none='Uninsulated',code='Code',sota='High');
def w(n,rows,fn=lambda r:r):
    open(T+n,'w').write('\n'.join(' & '.join(str(c) for c in r)+' \\\\' for r in rows)+'\n')
def row(cc,k,lab):
    v=R['matrix'][cc]['designs'][k];q=x[(x.city==cc)&(x.design==k)]
    b=q[q.clim=='current_2022'].iloc[0];h=q[q.clim=='ssp585_2080'].iloc[0]
    sp='--' if v['hvac']=='nv' else f"{v['setpoint']:.1f}"
    return [lab,f"{v['wwr']:.0f}",sp,f"{v['lpd']:.1f}",f"{v['ach']:.1f}",WL[v['wall']],v['glazing'].capitalize(),HV[v['hvac']],f"{b.lcc/1e6:.1f}",f"{b.co2/1e6:.1f}",f"{h.co2/1e6:.1f}",f"{v['maxdisc']:.0f}",f"{v['n_viol']}/9"]
L=[]
for cc in CITIES:
    L.append(['\\multicolumn{13}{l}{\\textit{'+N[cc]+'}}'])
    for k,lab in (('asbuilt','As built'),('current_2022','Base opt.'),('ssp585_2080','SSP5-8.5 2080 opt.'),('robust','Robust')): L.append(row(cc,k,lab))
open(T+'designs.tex','w').write('\n'.join(' & '.join(r)+' \\\\' for r in L)+'\n')
dd=d.pivot_table(index='city',columns=['sc','year'],values='dT')
open(T+'climate.tex','w').write('\n'.join(N[c]+' & '+' & '.join(f"{dd.loc[c,(s,y)]:.1f}" for y in (2050,2080) for s in SC)+' \\\\' for c in CITIES)+'\n')
A=R['asbuilt'];open(T+'asbuilt.tex','w').write('\n'.join(N[c]+f" & {A[c]['current_2022']['cool']:.0f} & {A[c]['current_2022']['E']:.0f} & "+' & '.join(f"{A[c][k]['dcool']:.0f}" for k in ('ssp245_2050','ssp585_2050','ssp245_2080','ssp585_2080'))+f" & {A[c]['ssp585_2080']['dE']:.0f}"+' \\\\' for c in CITIES)+'\n')
Sn=R['sens'];lab=dict(base='Base case',ef51='Grid factor 0.51',ef20='Grid factor 0.20',t06='Tariff USD 0.06',t24='Tariff USD 0.24',r03='Discount 3\\%',r08='Discount 8\\%')
open(T+'sens.tex','w').write('\n'.join(lab[n]+' & '+' & '.join(f"{Sn[c][n][dz]['lcc']:.1f} / {Sn[c][n][dz]['co2']:.1f}" for c in ('GDL','HMO') for dz in ('asbuilt','current_2022','robust'))+' \\\\' for n in lab)+'\n')
print('ok')
# surrogate comparison figure and tables
cmp=pd.read_csv('work/compare.csv');J=pd.read_csv('work/decision_all.csv');_r=pd.read_csv('work/decision_ref.csv');_r['clim']=_r.sc+'_'+_r.year.astype(str);_r['br']=_r.discomfort>195;_r['ex']=(_r.discomfort-195).clip(lower=0);J=pd.concat([J,_r],ignore_index=True);tm=json.load(open('work/compare.json'))['times']
ORD=['general','city','gp','gbm','rf','quadratic','linear'];ML=dict(general='General MLP',city='City MLP',gp='Gaussian process',gbm='Gradient boosting',rf='Random forest',quadratic='Quadratic',linear='Linear')
def gv(mode,out,test,col,m):
    q=cmp[(cmp['mode']==mode)&(cmp.output==out)&(cmp.test==test)&(cmp.city=='all')&(cmp.model==m)];return q[col].iloc[0]
fig,axs=plt.subplots(1,3,figsize=(7.4,2.5),gridspec_kw=dict(width_ratios=[1,1,1]))
for ax,(mode,out,t) in zip(axs[:2],(('mech','cool_load','Cooling CVRMSE (%)'),('nv','discomfort','Nat. vent. thermal disc. MAE (h)'))):
    col='cv' if out=='cool_load' else 'mae';v=[gv(mode,out,'unseen',col,m) for m in ORD];w=[gv(mode,out,'candidates',col,m) for m in ORD];y=np.arange(len(ORD))
    ax.barh(y-.19,v,.34,color='#2a78d6',label='Unseen sampled designs');ax.barh(y+.19,w,.34,color='#eb6834',label='Near-optimal candidates');ax.set_yticks(y,[ML[m] for m in ORD] if ax is axs[0] else ['']*len(ORD));ax.invert_yaxis();ax.set_title(t);ax.xaxis.grid(True,**grid);ax.set_axisbelow(True)
h_,l_=axs[0].get_legend_handles_labels()
b=J.groupby(['model','city']).br.sum().unstack().fillna(0).loc[['reference','general','city','gp']];bot=np.zeros(4);xs=np.arange(4)
for cc in CITIES:
    axs[2].bar(xs,b[cc].values,.6,bottom=bot,color=CO[cc],label=N[cc]);bot+=b[cc].values
for i,t in enumerate(bot): axs[2].text(i,t+.8,f'{int(t)}',ha='center',fontsize=8)
axs[2].set_xticks(xs,['Untuned\nMLP','Tuned\nMLP','City\nMLP','Gaussian\nprocess'],fontsize=6.5);axs[2].set_title('Selections over limit (of 108)');axs[2].legend(fontsize=6.3,loc='upper right');axs[2].set_ylim(0,92);axs[2].yaxis.grid(True,**grid);axs[2].set_axisbelow(True)
fig.tight_layout(w_pad=.6,rect=(0,.08,1,1));fig.legend(h_,l_,ncol=2,loc='lower left',fontsize=7,bbox_to_anchor=(.12,0));fig.savefig(F+'fig9_compare.pdf');plt.close()
RW=[]
for m in ORD:
    f=lambda *a:gv(*a,m)
    q=cmp[(cmp.city=='all')&(cmp.model==m)&(cmp.test=='candidates')&(cmp.output=='discomfort')].set_index('mode')
    tt=tm[m+'_mech']+tm[m+'_nv']+(2191 if m=='general' else 0)
    RW.append([ML[m],f"{f('mech','cool_load','unseen','cv'):.1f}",f"{f('mech','cool_load','candidates','cv'):.1f}",f"{f('mech','cool_load','hottest','cv'):.1f}",f"{f('mech','discomfort','unseen','mae'):.0f}",f"{f('mech','discomfort','candidates','mae'):.0f}",f"{f('nv','discomfort','unseen','mae'):.0f}",f"{f('nv','discomfort','candidates','mae'):.0f}",f"{q.loc['mech','acc']*100:.0f}",f"{q.loc['nv','acc']*100:.0f}",f"{tt:.0f}" if tt>=1 else '$<$1'])
open(T+'compare.tex','w').write('\n'.join(' & '.join(r)+' \\\\' for r in RW)+'\n')
D=J.groupby(['model','seed']).agg(br=('br','sum'),ex=('ex','sum'),lcc=('lcc','mean'),co2=('co2','mean'),mx=('discomfort','max')).reset_index()
Rw=[]
for m,l in (('reference','Untuned general MLP'),('general','Tuned general MLP'),('city','Tuned city MLPs'),('gp','Gaussian process')):
    g=D[D.model==m].sort_values('seed');a=J[J.model==m];Rw.append([l,' / '.join(str(int(i)) for i in g.br),f"{int(a.br.sum())}",f"{a.ex.sum():.0f}",f"{a.discomfort.max():.0f}",f"{a.lcc.mean()/1e6:.2f}",f"{a.co2.mean()/1e6:.2f}"])
open(T+'decision.tex','w').write('\n'.join(' & '.join(r)+' \\\\' for r in Rw)+'\n')
cd=R.get('clim_desc',{});open(T+'desc.tex','w').write('\n'.join(N[c]+f" & {cd[c]['meanT']:.1f} & {cd[c]['cdd18']:.0f} & {cd[c]['hdd18']:.0f} & {cd[c]['t05']:.1f} & {cd[c]['t95']:.1f} & {cd[c]['ghi']:.0f} & {cd[c]['tdp']:.1f} \\\\" for c in CITIES)+'\n')
print('ok2')

# appendix: best design per case
HV2=dict(chiller='Chiller',gshp='GSHP',nv='Nat. vent.');_o=x[x.design==x.clim].copy();_ord={k:i for i,k in enumerate(CLS)};_o['k']=_o.clim.map(_ord);_rows=[]
for cc in CITIES:
    _rows.append('\\multicolumn{10}{l}{\\textit{'+N[cc]+'}} \\\\')
    for _,a in _o[_o.city==cc].sort_values('k').iterrows():
        lab='Base' if a.clim=='current_2022' else SL[a.sc]+' '+str(a.year);sp='--' if a.hvac=='nv' else f"{a.setpoint:.1f}"
        _rows.append(f"{lab} & {a.wwr:.0f} & {sp} & {a.lpd:.1f} & {a.ach:.1f} & {WL[a.wall].replace('Uninsulated','None')} & {a.glazing.capitalize()} & {HV2[a.hvac]} & {a.lcc/1e6:.2f} / {a.co2/1e6:.2f} & {a.discomfort:.0f} \\\\")
open(T+'best.tex','w').write('\n'.join(_rows)+'\n');print('ok3')
