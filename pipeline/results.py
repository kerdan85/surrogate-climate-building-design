"""Collects all numbers quoted in the article into work/results.json, including sensitivity and learning-curve checks."""
import sys,json,pickle,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import econ
from surrogate import X,Yt,Yi,mk,metr,S
LIMIT=195.
x=pd.read_csv('work/cross_econ.csv');o=json.load(open('work/opt_verified.json'));R={}
x['Eex']=0
CL=o['CDMX']['clims'];REF='current_2022'
# as-built trajectories
ab=x[x.design=='asbuilt'];R['asbuilt']={}
for c,g in ab.groupby('city'):
    g=g.set_index('clim');b=g.loc[REF]
    R['asbuilt'][c]={k:dict(cool=g.cool_load[k]/1e3,E=g.E[k]/1e3,disc=g.discomfort[k],co2=g.co2[k]/1e6,lcc=g.lcc[k]/1e6,dcool=(g.cool_load[k]/b.cool_load-1)*100,dE=(g.E[k]/b.E-1)*100) for k in g.index}
# calibration ensemble
ce=pd.read_csv('work/calens.csv');ce['clim']=ce.sc+'_'+ce.year.astype(str);p=ce.pivot(index='design',columns='clim',values='cool_load')
R['ensemble']={k:dict(min=float(p[k].min()/1e3),max=float(p[k].max()/1e3),dmin=float((p[k]/p[REF]-1).min()*100),dmax=float((p[k]/p[REF]-1).max()*100)) for k in p}
# matrix analysis
R['matrix']={}
own=x[x.design==x.clim].set_index(['city','clim'])
x['bl']=[own.lcc[(c,k)] for c,k in zip(x.city,x.clim)];x['bc']=[own.co2[(c,k)] for c,k in zip(x.city,x.clim)]
x['regret']=0.5*(x.lcc/x.bl-1)+0.5*(x.co2/x.bc-1);x['viol']=x.discomfort>LIMIT
x.to_csv('work/cross_econ.csv',index=False)
for c,g in x.groupby('city'):
    m={}
    for d,h in g.groupby('design'):
        h=h.set_index('clim');m[d]=dict(n_viol=int(h.viol.sum()),maxdisc=float(h.discomfort.max()),maxreg=float(h.regret.max()*100),lcc=float(h.lcc.mean()/1e6),co2=float(h.co2.mean()/1e6),co2max=float(h.co2.max()/1e6),E=float(h.E.mean()/1e3),hvac=h.hvac.iloc[0],wwr=float(h.wwr.iloc[0]),setpoint=float(h.setpoint.iloc[0]),lpd=float(h.lpd.iloc[0]),ach=float(h.ach.iloc[0]),orient=float(h.orient.iloc[0]),wall=h.wall.iloc[0],glazing=h.glazing.iloc[0],viol=h.viol.to_dict(),disc=h.discomfort.to_dict())
    off=g[(g.design!=g.clim)&(g.design.isin(CL))];R['matrix'][c]=dict(designs=m,offdiag_viol=float(off.viol.mean()),offdiag_n=len(off),offdiag_viol_n=int(off.viol.sum()),own_viol=int(g[g.design==g.clim].viol.sum()))
# sensitivity of ranking (as-built, current-optimum and robust designs), recomputed from the same simulated loads
R['sens']={}
def ev(g,ef=econ.EF,r=econ.DISC,t=econ.TARIFF,nv=None,mult=1.0):
    C=dict(econ.C_HVAC)
    lc=[];
    for _,a in g.iterrows():
        cx=a.cx
        if nv is not None and a.hvac=='nv': cx=cx+(nv-C['nv'])*econ.COND
        lc.append(econ.lcc(cx,a.E,a.hvac,r,t))
    return np.array(lc),econ.lcca(g.emb.values,g.E.values,ef)
S0=dict(base={},ef51=dict(ef=.51),ef20=dict(ef=.20),t06=dict(t=.06),t24=dict(t=.24),r03=dict(r=.03),r08=dict(r=.08))
for c in o:
    gg=x[(x.city==c)&(x.clim=='ssp585_2080')&(x.design.isin(['asbuilt','current_2022','robust']))].set_index('design')
    R['sens'][c]={}
    for n,k in S0.items():
        l,ca=ev(gg,**k);R['sens'][c][n]={d:dict(lcc=float(l[i]/1e6),co2=float(ca[i]/1e6)) for i,d in enumerate(gg.index)}
    # NV investment that closes the LCC gap to the robust design
    l,_=ev(gg);R['sens'][c]['nv_gap_MUSD']=float((l[list(gg.index).index('robust')]-l[list(gg.index).index('current_2022')])/1e6)
# LCC composition, as-built CDMX
a=x[(x.city=='CDMX')&(x.design=='asbuilt')&(x.clim==REF)].iloc[0]
pv=econ.pvf();R['lcc_parts']=dict(struct=econ.C_STRUCT*econ.AREA_TOT/1e6,total=a.lcc/1e6,cx=a.cx/1e6,energy_pv=a.E*econ.TARIFF*pv/1e6)
# validation at optima
v=pd.read_csv('work/val_optima.csv');m=v[v.hvac!='nv'];R['val_opt']=dict(n=len(v),n_mech=len(m),cool_cv=float(np.sqrt(((m.cool_p-m.cool_t)**2).mean())/m.cool_t.mean()*100),cool_bias=float((m.cool_p-m.cool_t).mean()/m.cool_t.mean()*100),cool_maxape=float((abs(m.cool_p-m.cool_t)/m.cool_t).max()*100),dis_mae=float(abs(v.dis_p-v.dis_t).mean()),acc=float(((v.dis_p<=LIMIT)==(v.dis_t<=LIMIT)).mean()),fp=float(((v.dis_p<=LIMIT)&(v.dis_t>LIMIT)).sum()),fn=float(((v.dis_p>LIMIT)&(v.dis_t<=LIMIT)).sum()))
ver=pd.read_csv('work/verify1.csv');R['verify']=dict(n=len(ver),feas=float((ver.discomfort<=LIMIT).mean()),by={f'{a}_{b}':[int(g.shape[0]),float((g.discomfort<=LIMIT).mean())] for (a,b),g in ver.groupby(['city','hvac'])},nv_feas=float((ver[ver.hvac=='nv'].discomfort<=LIMIT).mean()))
# screening vs NSGA
s=pd.read_csv('work/screen.csv');s['dl']=(s.nsga_min_lcc/s.screen_min_lcc-1)*100;s['dc']=(s.nsga_min_carbon/s.screen_min_carbon-1)*100
R['screen']=dict(n_better_lcc=int((s.dl<0).sum()),n=len(s),worst_nsga_lcc=float(s.dl.max()),best_nsga_lcc=float(s.dl.min()),n_better_c=int((s.dc<0).sum()),worst_nsga_c=float(s.dc.max()),best_nsga_c=float(s.dc.min()),feas={c:[float(g.feasible_share.min()),float(g.feasible_share.max())] for c,g in s.groupby('city')})
# reference-vs-tuned network and learning curve on unseen designs
df=pd.read_csv('work/doe.csv');cl=pickle.load(open('work/clim.pkl','rb'));tid=set(json.load(open('work/test_ids.json')));SM=json.load(open('work/surrogate.json'))
R['surrogate']=SM;R['lc']={};R['ref']={}
rng=np.random.default_rng(3)
for mode in ['mech','nv']:
    d=df[df['mode']==mode].reset_index(drop=True);te=d.idx.isin(tid).values;tr=~te;XX=X(d,cl);YY=Yt(d,mode);A=Yi(YY[te],mode);hp=SM[mode]['hp']
    ref=dict(hidden=[64,64],alpha=1e-3,lr=1e-3,activation='relu',batch=128)
    P=Yi(np.mean([mk(**ref,seed=s).fit(XX[tr],YY[tr]).predict(XX[te]) for s in range(5)],0),mode);i=0 if mode=='mech' else 0
    R['ref'][mode]={n:metr(A[:,j],P[:,j]) for j,n in (((0,'cool_load'),(3,'E_ch')) if mode=='mech' else ((0,'discomfort'),(1,'disc_hot')))}
    ids=np.array(sorted(set(d.idx[tr])));R['lc'][mode]={}
    for fr in (.25,.5,.75,1.):
        sub=rng.choice(ids,int(round(fr*len(ids))),replace=False);ss=d.idx.isin(sub).values
        P=Yi(np.mean([mk(**hp,seed=s).fit(XX[ss],YY[ss]).predict(XX[te]) for s in range(3)],0),mode)
        R['lc'][mode][str(fr)]=dict(n_designs=len(sub),n_sims=int(ss.sum()),**{n:metr(A[:,j],P[:,j])['cvrmse'] for j,n in (((0,'cool_load'),(3,'E_ch')) if mode=='mech' else ((0,'discomfort'),(1,'disc_hot')))})
    print(mode,R['ref'][mode],R['lc'][mode],flush=True)
d=pd.read_csv('work/epw/deltas.csv');R['deltas']=d[['city','sc','year','dT','meanT','maxT']].to_dict('records')
json.dump(R,open('work/results.json','w'),indent=1,default=float)
# superseded in R1 by decision_fair.py and decision_stats.py
# A_=pd.read_csv('work/decision.csv');A_['model']=A_.lab;A_['seed']='1';B_=pd.read_csv('work/decision_seeds.csv');Z_=pd.concat([A_,B_]);Z_['clim']=Z_.sc+'_'+Z_.year.astype(str);Z_['br']=Z_.discomfort>LIMIT;Z_['ex']=(Z_.discomfort-LIMIT).clip(lower=0);Z_.to_csv('work/decision_all.csv',index=False)
# added checks: comfort-limit and HVAC-cost sensitivity, climate descriptors
R=json.load(open('work/results.json'));x=pd.read_csv('work/cross_econ.csv')
off=x[x.design.isin(CL)&(x.design!=x.clim)]
R['limit_sens']={str(L):{c:int((g.discomfort>L).sum()) for c,g in off.groupby('city')}|{'all':int((off.discomfort>L).sum())} for L in (117,195,390)}
R['limit_own']={str(L):{c:[int(((g.design==k)&(g.discomfort<=L)).sum()) for k in ['asbuilt','robust']] for c,g in x.groupby('city')} for L in (117,195,390)}
R['hvac_sens']={}
for name,f in dict(mech_m30=(.7,1),mech_p30=(1.3,1),nv_100=(1,100),nv_200=(1,200)).items():
    R['hvac_sens'][name]={}
    for c in ('GDL','CUE'):
        g=x[(x.city==c)&(x.clim=='current_2022')].set_index('design');v={}
        for d in ('current_2022','robust','asbuilt'):
            a=g.loc[d];u=econ.C_HVAC[a.hvac];nu=u*f[0] if a.hvac!='nv' else f[1]*1.0 if f[1]!=1 else u
            cx=a.cx+(nu-u)*econ.COND;r=econ.DISC;h=nu*econ.COND;v[d]=(cx+econ.pvf(r)*(a.E*econ.TARIFF+econ.OM[a.hvac]*h)+h*(1+r)**-25)/1e6
        R['hvac_sens'][name][c]=v
cc=pickle.load(open('work/clim.pkl','rb'));R['clim_desc']={c:{k:float(v) for k,v in cc[(c,'current',2022)].items()} for c in ['CDMX','GDL','CUE','HMO']}
# hot share of discomfort for designs in hottest and base climates
R['hot_share']={c:{k:float(g[g.clim==k].disc_hot.sum()/max(g[g.clim==k].discomfort.sum(),1)) for k in ('current_2022','ssp585_2080')} for c,g in x[x.hvac=='nv'].groupby('city')}
json.dump(R,open('work/results.json','w'),indent=1,default=float)
