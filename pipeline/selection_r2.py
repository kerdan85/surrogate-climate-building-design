"""R2: sensitivity of the verified selections and of the regret-based robust designs to the cost/carbon weights,
per-case design gains, and agreement between the surrogate and EnergyPlus among the 15 verified candidates of each case.
Inputs: work/verify1.csv, work/gain.csv, work/gain_r1.csv, work/robust_shortlist_*.csv, work/models.pkl.
Outputs: work/selection_weights.csv, work/robust_costweights.csv, work/percase_r2.csv, work/selection_r2.json."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd
from scipy.stats import kendalltau
from optimise import pred,objectives,LIMIT
from verify import ideal
COLS=['wwr','setpoint','lpd','orient','ach','wall','glazing','hvac'];WS=(0,0.25,0.5,0.75,1)
def pick(lcc,co2,ok,w):
    """Weighted distance to the utopia point after min-max scaling over the compliant candidates (w = weight on cost)."""
    idx=np.where(ok)[0]
    if len(idx)==0: return None
    L,C=lcc[idx],co2[idx];nl=(L-L.min())/(L.max()-L.min()+1e-9);nc=(C-C.min())/(C.max()-C.min()+1e-9)
    return int(idx[np.argmin(np.sqrt(w*nl**2+(1-w)*nc**2))])
V=pd.read_csv('work/verify1.csv');G1=pd.read_csv('work/gain_r1.csv');G0=pd.read_csv('work/gain.csv')
W=[];R=[]
for (c,lab),g in V.groupby(['city','lab'],sort=False):
    g=g.reset_index(drop=True);sc,y=lab.split('_');y=int(y);ok=(g.discomfort<=LIMIT).values;l,co=g.lcc.values,g.co2.values
    b=pick(l,co,ok,0.5)
    for w in WS:
        i=pick(l,co,ok,w)
        W.append(dict(city=c,clim=lab,w=w,changed=int(i!=b),dlcc=(l[i]/l[b]-1)*100,dco2=(co[i]/co[b]-1)*100,hvac=g.hvac[i],hvac_changed=int(g.hvac[i]!=g.hvac[b])))
    pl,dis,li=pred(g[COLS],(c,sc,y));E,lc,ca=objectives(g[COLS],pl,li)
    s=pick(lc,ca,dis<=LIMIT,0.5)
    if s is None: s=int(np.argmin(dis))
    nv=(g.hvac=='nv').values
    R.append(dict(city=c,clim=lab,n_cand=len(g),n_ok=int(ok.sum()),hvac=g.hvac[b],tau_lcc=kendalltau(lc,l)[0],tau_co2=kendalltau(ca,co)[0],
                  sur_pick_same=int(s==b),sur_pick_ok=int(ok[s]),sur_dlcc=(l[s]/l[b]-1)*100,sur_dco2=(co[s]/co[b]-1)*100,
                  acc=float(((dis<=LIMIT)==ok).mean()),false_pass=int(((dis<=LIMIT)&~ok).sum()),false_fail=int(((dis>LIMIT)&ok).sum()),
                  mae_dis_nv=float(np.abs(dis-g.discomfort.values)[nv].mean()) if nv.any() else np.nan,
                  lcc_err=float(np.abs(lc/l-1).mean()*100),co2_err=float(np.abs(ca/co-1).mean()*100)))
W=pd.DataFrame(W);R=pd.DataFrame(R)
g1=G1[['city','clim','sobol_n','sobol_dl','sobol_dc','sobol_dominated','all_n','all_dl','all_dc','all_dominated']]
g0=G0.assign(asb_dl=(G0.s_lcc/G0.a_lcc-1)*100,asb_dc=(G0.s_co2/G0.a_co2-1)*100,asb_dE=(G0.s_E/G0.a_E-1)*100)[['city','clim','asb_dl','asb_dc','asb_dE']]
R=R.merge(g1,on=['city','clim']).merge(g0,on=['city','clim'])
# robust designs: cost/carbon weights in the regret (pooled verified candidates + shortlist, comfort weight 1 and hard constraint)
RB=[]
for c in ['CDMX','GDL','CUE','HMO']:
    T2=pd.read_csv(f'work/robust_shortlist_{c}.csv');T2['clim']=T2.sc+'_'+T2.year.astype(str)
    best=ideal(pd.concat([V[V.city==c].assign(clim=lambda q:q.lab),T2]))
    for wl in (0.25,0.5,0.75):
        T2['reg']=[wl*(a/best[k][0]-1)+(1-wl)*(b/best[k][1]-1) for a,b,k in zip(T2.lcc,T2.co2,T2.clim)]
        g=T2.groupby('lab').agg(maxreg=('reg','max'),maxdis=('discomfort','max'),hvac=('hvac','first'))
        for Wc in (1.0,1e6):
            pen=g.maxreg+Wc*np.clip(g.maxdis/LIMIT-1,0,None);k=pen.idxmin()
            RB.append(dict(city=c,w_cost=wl,w_comfort=Wc,choice=k,hvac=g.hvac[k],maxreg=g.maxreg[k]*100,maxdis=g.maxdis[k]))
RB=pd.DataFrame(RB)
W.to_csv('work/selection_weights.csv',index=False);R.to_csv('work/percase_r2.csv',index=False);RB.to_csv('work/robust_costweights.csv',index=False)
q=lambda s:dict(mean=float(s.mean()),median=float(s.median()),q25=float(s.quantile(.25)),q75=float(s.quantile(.75)),min=float(s.min()),max=float(s.max()))
out=dict(weights={str(w):dict(changed=int(d.changed.sum()),dlcc=q(d.dlcc),dco2=q(d.dco2),hvac_changed=int(d.hvac_changed.sum())) for w,d in W.groupby('w')},
         n_ok=q(R.n_ok),tau_lcc=q(R.tau_lcc),tau_co2=q(R.tau_co2),sur_pick_same=int(R.sur_pick_same.sum()),sur_pick_bad=R.loc[R.sur_pick_ok==0,['city','clim']].values.tolist(),
         sur_diff_dlcc=q(R.sur_dlcc[R.sur_pick_same==0]),sur_diff_dco2=q(R.sur_dco2[R.sur_pick_same==0]),acc=q(R.acc),false_pass=int(R.false_pass.sum()),false_fail=int(R.false_fail.sum()),
         sobol_dl=q(R.sobol_dl),sobol_dc=q(R.sobol_dc),all_dl=q(R.all_dl),all_dc=q(R.all_dc),asb_dl=q(R.asb_dl),asb_dc=q(R.asb_dc),asb_dE=q(R.asb_dE),
         sobol_not_lower_cost=R.loc[R.sobol_dl>=0,['city','clim']].values.tolist(),sobol_not_lower_co2=R.loc[R.sobol_dc>=0,['city','clim','sobol_dc']].values.tolist(),
         all_dominated=R.loc[R.all_dominated>0,['city','clim']].values.tolist(),all_not_lower_co2=int((R.all_dc>=0).sum()),all_not_lower_cost=int((R.all_dl>=0).sum()),
         all_neither=int(((R.all_dc>=0)&(R.all_dl>=0)).sum()))
json.dump(out,open('work/selection_r2.json','w'),indent=1,default=str)
pd.set_option('display.width',220)
print(W.groupby('w').agg(changed=('changed','sum'),dlcc=('dlcc','mean'),dlmin=('dlcc','min'),dlmax=('dlcc','max'),dco2=('dco2','mean'),dcmin=('dco2','min'),dcmax=('dco2','max'),hv=('hvac_changed','sum')).round(2))
print(RB.round(3).to_string())
print(json.dumps({k:out[k] for k in ['n_ok','tau_lcc','tau_co2','sur_pick_same','sur_pick_bad','sur_diff_dlcc','sur_diff_dco2','false_pass','false_fail']},default=str,indent=0))
print(json.dumps({k:out[k] for k in ['sobol_dl','sobol_dc','all_dl','all_dc','asb_dl','asb_dc','asb_dE','sobol_not_lower_cost','sobol_not_lower_co2','all_dominated','all_not_lower_co2','all_not_lower_cost','all_neither']},default=str,indent=0))
