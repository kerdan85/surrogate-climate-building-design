"""R1 figures and tables: calibration to gross demand (Fig. 3), equal-effort surrogate comparison (Fig. 9, Tables
compare/decision), errors near the comfort limit and learning curve (Fig. 10), Monte Carlo and alternative weather
(Fig. 11). Run after the R1 chain and figures.py."""
import json,os
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
F='figures/';T='paper/tables/';os.makedirs(T,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.labelcolor':'#3a3a38','xtick.color':'#52514e','ytick.color':'#52514e','axes.titlesize':8.5,'axes.titleweight':'bold','legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight','pdf.fonttype':42})
CO=dict(CDMX='#2a78d6',GDL='#eb6834',CUE='#1baf7a',HMO='#eda100');N=dict(CDMX='Mexico City',GDL='Guadalajara',CUE='Cuernavaca',HMO='Hermosillo');CITIES=['CDMX','GDL','CUE','HMO']
grid=dict(color='#e6e5e0',lw=.6);INK='#3a3a38';MUTED='#8a8984'
MC=dict(general='#2a78d6',city='#eb6834',gp='#1baf7a',reference='#8a8984',xgb='#eda100')
ML=dict(general='Tuned general MLP',city='Tuned city MLPs',gp='Gaussian process',xgb='XGBoost',reference='Untuned general MLP',rf='Random forest',quadratic='Quadratic',linear='Linear')

# ---- Fig. 3: calibration
c=json.load(open('work/calib2.json'));net=np.array(c['net'])/1e3;pv=np.array(c['pv']);tg=np.array(c['target'])
acc=[r for r in c['results'] if r[2]<=15 and abs(r[3])<=5];S_=np.array([r[1] for r in acc]);best=np.array(c['results'][0][1])
fig,ax=plt.subplots(figsize=(5.4,2.6));mo=np.arange(12)
ax.bar(mo,net,.62,color='#c9c8c2',label='Billed (net of campus PV)');ax.bar(mo,pv,.62,bottom=net,color='#f4cf7a',label='Estimated PV generation')
ax.fill_between(mo,S_.min(0),S_.max(0),color='#b7d3f6',alpha=.8,lw=0,label=f'Acceptable sets in sample ({len(acc)})')
ax.plot(mo,best,color='#2a78d6',lw=2,label='Simulated, best set');ax.plot(mo,tg,lw=0,marker='o',ms=4,color='#0b0b0b',label='Gross target')
ax.set_xticks(mo,list('JFMAMJJASOND'));ax.set_ylabel('Electricity (MWh/month)');ax.set_ylim(0,112);ax.yaxis.grid(True,**grid);ax.set_axisbelow(True)
ax.set_ylim(0,105);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=6.8);fig.savefig(F+'fig3_calibration.pdf');plt.close()

# ---- equal-effort comparison
cf=pd.read_csv('work/compare_fair.csv');er=pd.read_csv('work/erroran.csv').set_index('model');rel=pd.read_csv('work/reliability.csv')
D=pd.read_csv('work/decision_fair.csv');D['br']=D.discomfort>195;D['ex']=(D.discomfort-195).clip(lower=0);ST=json.load(open('work/decision_stats.json'));INFO=json.load(open('work/fair_info.json'))
cand=pd.read_csv('work/cand_fair.csv');pred=json.load(open('work/erroran_pred.json'));nvm=(cand.hvac=='nv').values
def cv(mode,out,test,m):
    q=cf[(cf['mode']==mode)&(cf.output==out)&(cf.test==test)&(cf.model==m)];return float(q.cv.iloc[0])
def mae(mode,out,test,m):
    q=cf[(cf['mode']==mode)&(cf.output==out)&(cf.test==test)&(cf.model==m)];return float(q.mae.iloc[0])
ORD=['general','city','gp','xgb','reference','rf','quadratic','linear']
fig,axs=plt.subplots(1,3,figsize=(7.4,2.7))
for ax,(mode,out,t,f) in zip(axs[:2],(('mech','cool_load','Cooling, CVRMSE (%)',cv),('nv','discomfort','NV discomfort, CVRMSE (%)',cv))):
    v=[f(mode,out,'unseen',m) for m in ORD];w=[f(mode,out,'hottest',m) for m in ORD];y=np.arange(len(ORD))
    ax.barh(y-.19,v,.34,color='#2a78d6',label='Unseen designs');ax.barh(y+.19,w,.34,color='#eb6834',label='Hottest-scenario hold-out')
    ax.set_yticks(y,[ML[m] for m in ORD] if ax is axs[0] else ['']*len(ORD),fontsize=7);ax.invert_yaxis();ax.set_title(t);ax.xaxis.grid(True,**grid);ax.set_axisbelow(True)
    if mode=='nv': ax.set_xlim(0,40);[ax.text(39.5,yy+(.19 if k else -.19),f'{vv:.0f}',ha='right',va='center',fontsize=6,color=INK) for yy,a,b in zip(y,v,w) for k,vv in ((0,a),(1,b)) if vv>40]
h_,l_=axs[0].get_legend_handles_labels()
M5=['general','city','gp','xgb','reference'];b=D.groupby(['model','city']).br.sum().unstack().reindex(columns=CITIES).fillna(0).loc[M5];xs=np.arange(len(M5))
bot=np.zeros(len(M5))
for cc in CITIES:
    if b[cc].sum()>0: axs[2].bar(xs,b[cc].values,.6,bottom=bot,color=CO[cc],label=N[cc]);bot+=b[cc].values
for i,t in enumerate(b.sum(1).values): axs[2].text(i,t+.25,f'{int(t)}',ha='center',fontsize=8,color=INK)
axs[2].set_xticks(xs,['Tuned\ngeneral','City\nMLPs','GP','XGB','Untuned'],fontsize=6.5);axs[2].set_title('Breaches (of 108)');axs[2].set_ylim(0,11);axs[2].yaxis.grid(True,**grid);axs[2].set_axisbelow(True)
axs[2].legend(fontsize=6.3,loc='upper left')
fig.tight_layout(w_pad=.6,rect=(0,.08,1,1));fig.legend(h_,l_,ncol=2,loc='lower left',fontsize=7,bbox_to_anchor=(.14,0));fig.savefig(F+'fig9_compare.pdf');plt.close()

tfit={m:INFO['mech'][m]['s']+INFO['nv'][m]['s'] for m in ('xgb',)};tfit['gp']=INFO['mech']['gp']['s']+INFO['nv']['gp']['s']
tfit['city']=sum(v['s'] for md in ('mech','nv') for v in INFO[md]['city'].values());tfit['general']=INFO['mech']['general']['s']+INFO['nv']['general']['s']
RW=[]
for m in ORD:
    e=er.loc[m] if m in er.index else None;dash='--'
    RW.append([ML[m],f"{cv('mech','cool_load','unseen',m):.1f}",f"{cv('mech','cool_load','hottest',m):.1f}",f"{cv('mech','E_ch','unseen',m):.1f}",
               f"{mae('nv','discomfort','unseen',m):.0f}",f"{mae('nv','discomfort','hottest',m):.0f}",
               f"{e.mae_nv:.0f}" if e is not None else dash,f"{e.mae_band:.0f}" if e is not None else dash,
               f"{int(e.false_feasible)} / {int(e.false_infeasible)}" if e is not None else dash,f"{e.tau_co2:.2f}" if e is not None else dash,
               (f"{tfit[m]:.0f}" if m in tfit else dash)])
open(T+'compare.tex','w').write('\n'.join(' & '.join(r)+' \\\\' for r in RW)+'\n')
G=D.groupby(['model','seed']).agg(br=('br','sum')).reset_index();Rw=[]
for m in M5:
    g=G[G.model==m].sort_values('seed');a=D[D.model==m];s=ST.get(m)
    p='--' if s is None else (f"{s['p_mcnemar']:.2f}")
    dl='--' if s is None else f"{s['d_lcc_pct']:+.2f} [{s['d_lcc_ci'][0]:+.2f}, {s['d_lcc_ci'][1]:+.2f}]"
    dc='--' if s is None else f"{s['d_co2_pct']:+.2f} [{s['d_co2_ci'][0]:+.2f}, {s['d_co2_ci'][1]:+.2f}]"
    Rw.append([ML[m],' / '.join(str(int(i)) for i in g.br),f"{int(a.br.sum())}",f"{a.ex.sum():.0f}",f"{a.discomfort.max():.0f}",p,dl,dc])
open(T+'decision.tex','w').write('\n'.join(' & '.join(r)+' \\\\' for r in Rw)+'\n')

# ---- Fig. 10: errors near the limit (NV candidates) and learning curve
lc=pd.read_csv('work/lc_r1.csv')
fig,axs=plt.subplots(1,3,figsize=(7.4,2.5))
t=cand.discomfort.values
for m in ['general','city','gp','reference']:
    p=np.array(pred[m]['dis']);mk=nvm;axs[0].scatter(t[mk],p[mk],s=3,alpha=.35,lw=0,color=MC[m],label=ML[m]) if m in('general','reference') else None
axs[0].plot([0,420],[0,420],color='#52514e',lw=.8);axs[0].axvline(195,color=MUTED,lw=.7,ls='--');axs[0].axhline(195,color=MUTED,lw=.7,ls='--')
axs[0].set_xlim(0,420);axs[0].set_ylim(0,420);axs[0].set_xlabel('EnergyPlus (h)');axs[0].set_ylabel('Surrogate (h)');axs[0].set_title('Near-optimal NV candidates');axs[0].legend(fontsize=6.3,markerscale=3,loc='upper left')
cen={'(0.0, 100.0]':50,'(100.0, 150.0]':125,'(150.0, 175.0]':162.5,'(175.0, 195.0]':185,'(195.0, 215.0]':205,'(215.0, 250.0]':232.5,'(250.0, 300.0]':275,'(300.0, 1000000000.0]':330}
for m in ['general','city','gp','reference','xgb']:
    q=rel[(rel.model==m)&(rel.n>=10)];axs[1].plot([cen[b] for b in q.bin],q.share_ok*100,marker='o',ms=3.5,lw=1.6,color=MC[m],label=ML[m])
axs[1].axvline(195,color=MUTED,lw=.7,ls='--');axs[1].set_xlabel('Predicted thermal discomfort (h)');axs[1].set_ylabel('Share meeting limit in EnergyPlus (%)');axs[1].set_title('Reliability near the limit');axs[1].legend(fontsize=6,loc='upper right');axs[1].yaxis.grid(True,**grid);axs[1].set_axisbelow(True)
for mode,col,lab,key in (('mech','#2a78d6','Cooling CVRMSE, mech. (%)','cool_cv_unseen'),('nv','#eb6834','NV disc. MAE / 10 (h)','dis_mae_unseen')):
    q=lc[(lc['mode']==mode)&lc.set.str.startswith('sobol_')&~lc.set.isin(['sobol_all','sobol_all+infill'])].drop_duplicates('n_designs');q2=lc[(lc['mode']==mode)&lc.set.isin(['sobol_all','sobol_all+infill'])]
    sc=1 if mode=='mech' else .1;axs[2].plot(q.n_designs,q[key]*sc,marker='o',ms=3.5,lw=1.6,color=col,label=lab+', Sobol')
    a=q2[q2.set=='sobol_all'].iloc[0];bb=q2[q2.set=='sobol_all+infill'].iloc[0];axs[2].annotate('',xy=(bb.n_designs,bb[key]*sc),xytext=(a.n_designs,a[key]*sc),arrowprops=dict(arrowstyle='->',color=col,lw=1.2))
    axs[2].plot([bb.n_designs],[bb[key]*sc],marker='s',ms=4.5,lw=0,color=col)
axs[2].set_xlabel('Training designs');axs[2].set_title('Learning curve (square: + infill)');axs[2].legend(fontsize=6,loc='upper right');axs[2].yaxis.grid(True,**grid);axs[2].set_axisbelow(True);axs[2].set_ylim(0)
fig.tight_layout(w_pad=.8);fig.savefig(F+'fig10_errors.pdf');plt.close()

# ---- Fig. 11: Monte Carlo savings and alternative weather
ms=pd.read_csv('work/mc_summary.csv');W=pd.read_csv('work/weather_alt.csv')
fig,axs=plt.subplots(1,2,figsize=(7.4,2.6),gridspec_kw=dict(width_ratios=[1.35,1]))
DS=['current_2022','ssp585_2080','robust'];DL=dict(current_2022='Base opt.',ssp585_2080='2080 opt.',robust='Robust');pos=0;ticks=[];tl=[]
for cc in CITIES:
    for k in DS:
        q=ms[(ms.city==cc)&(ms.design==k)]
        for j,(col,lab) in enumerate((('dlcc','Life-cycle cost'),('dco2','Carbon'))):
            v=q[col].values*100;lo,mid,hi=np.percentile(v,[5,50,95]);x=pos+(j-.5)*.34
            axs[0].vlines(x,lo,hi,color=CO[cc],lw=2.2,alpha=.9 if j else .55);axs[0].plot(x,mid,marker='o' if j else 's',ms=3.5,color=CO[cc],mec='white',mew=.5)
        ticks.append(pos);tl.append(DL[k]);pos+=1
    pos+=.6
axs[0].axhline(0,color='#52514e',lw=.8);axs[0].set_xticks(ticks,tl,rotation=90,fontsize=6.3);axs[0].set_ylabel('Change vs as built (%)');axs[0].set_title('Monte Carlo, 5th–95th percentile');axs[0].yaxis.grid(True,**grid);axs[0].set_axisbelow(True)
from matplotlib.lines import Line2D
axs[0].legend(handles=[Line2D([],[],marker='s',lw=0,color=MUTED,label='Life-cycle cost (left)'),Line2D([],[],marker='o',lw=0,color=INK,label='Carbon (right)')]+[Line2D([],[],lw=2.2,color=CO[c],label=N[c]) for c in CITIES],fontsize=6.3,loc='upper center',bbox_to_anchor=(.5,-.42),ncol=3)
q=W[(W.city=='CDMX')&(W.lab!='asbuilt')].pivot_table(index=['sc','lab'],columns='weather',values='discomfort')
labs=['current_2022','ssp245_2080','ssp585_2080','robust'];LL=dict(current_2022='Base opt.',ssp245_2080='Own-SSP 2080 opt.',ssp585_2080='Own-SSP 2080 opt.',robust='Robust');y=0;yt=[];yl=[]
for sc,scl in (('ssp245','SSP2-4.5 2080'),('ssp585','SSP5-8.5 2080')):
    for k in ['current_2022',f'{sc}_2080','robust']:
        r=q.loc[(sc,k)]
        for j,(w,col) in enumerate((('shift','#8a8984'),('stretch','#2a78d6'),('uhi','#eb6834'))):
            axs[1].barh(y+(j-1)*.26,r[w],.24,color=col,label={'shift':'Delta shift','stretch':'Stretched','uhi':'+ heat island'}[w] if y==0 else None)
        yt.append(y);yl.append(f'{LL[k]}, {scl}');y+=1
    y+=.4
axs[1].axvline(195,color=INK,lw=.8,ls='--');axs[1].set_yticks(yt,yl,fontsize=6.3);axs[1].invert_yaxis();axs[1].set_xlabel('Thermal discomfort (h)');axs[1].set_title('Mexico City, alternative weather');axs[1].legend(fontsize=6.3,loc='upper center',bbox_to_anchor=(.4,-.33),ncol=3);axs[1].xaxis.grid(True,**grid);axs[1].set_axisbelow(True)
fig.tight_layout(w_pad=1.0);fig.savefig(F+'fig11_uncertainty.pdf');plt.close()
print('ok r1')
