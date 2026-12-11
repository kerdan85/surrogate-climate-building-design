"""R1, reviewer comment 5: why does the surrogate with the lowest test error not give the most reliable designs?
Every surrogate is scored on the pooled near-optimal candidates (proposed by any surrogate, simulated in EnergyPlus):
thermal-discomfort error overall and near the 195 h limit, bias, false-feasible and false-infeasible rates, rank
agreement (Kendall tau) of cost and carbon within each case, a reliability table, and error versus distance to the
design-space bounds."""
import sys,json,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from scipy.stats import kendalltau
import optimise as O
from decision_fair import models_for,LAB,S
L=O.LIMIT
C=pd.read_csv(S+'/work/cand_fair.csv');Xc=np.array([json.loads(s) for s in C.x]);F=pickle.load(open(S+'/work/models_fair.pkl','rb'));O.M0=dict(O.M)
rows=[];P={}
for lab in LAB:
    pd_=np.zeros(len(C));pl=np.zeros(len(C));li=np.zeros(len(C))
    for (c,sc,y),g in C.groupby(['city','sc','year']):
        O.M.clear();O.M.update(models_for(lab,c,F));ix=g.index.values;D=O.decode(Xc[ix]);a,b,e=O.pred(D,(c,sc,int(y)));pl[ix]=a;pd_[ix]=b;li[ix]=e
    E,lc,ca=O.objectives(O.decode(Xc),pl,li);P[lab]=dict(dis=pd_,lcc=lc,co2=ca)
t=C.discomfort.values;band=np.abs(t-L)<=60;lo=(Xc-O.LO)/(O.HI-O.LO);edge=np.minimum(lo,1-lo)[:,[0,1,2,4]].min(1)<0.1
for lab in LAB:
    p=P[lab]['dis'];e=p-t;taus=[]
    for _,g in C.groupby(['city','sc','year']):
        ix=g.index.values
        if len(ix)>=5: taus.append([kendalltau(P[lab]['lcc'][ix],C.lcc.values[ix])[0],kendalltau(P[lab]['co2'][ix],C.co2.values[ix])[0]])
    taus=np.nanmean(np.array(taus),0)
    def m(mask): return float(np.abs(e[mask]).mean())
    rows.append(dict(model=lab,n=len(t),mae=m(np.ones(len(t),bool)),mae_band=m(band),n_band=int(band.sum()),bias=float(e.mean()),bias_band=float(e[band].mean()),
        acc=float(((p<=L)==(t<=L)).mean()),false_feasible=int(((p<=L)&(t>L)).sum()),false_infeasible=int(((p>L)&(t<=L)).sum()),ff_rate=float(((p<=L)&(t>L)).sum()/max((p<=L).sum(),1)),
        tau_lcc=float(taus[0]),tau_co2=float(taus[1]),mae_edge=m(edge),mae_inner=m(~edge),
        mae_nv=m((C.hvac=='nv').values),mae_mech=m((C.hvac!='nv').values),lcc_mape=float(np.abs(P[lab]['lcc']/C.lcc-1).mean()*100),co2_mape=float(np.abs(P[lab]['co2']/C.co2-1).mean()*100)))
R=pd.DataFrame(rows);R.to_csv(S+'/work/erroran.csv',index=False);print(R.round(3).to_string())
# reliability: observed share feasible by predicted-discomfort bin
bins=[0,100,150,175,195,215,250,300,1e9];rel=[]
for lab in LAB:
    b=pd.cut(P[lab]['dis'],bins);g=pd.DataFrame(dict(b=b,ok=t<=L)).groupby('b',observed=False).ok.agg(['mean','size'])
    for k,r in g.iterrows(): rel.append(dict(model=lab,bin=str(k),share_ok=r['mean'],n=int(r['size'])))
pd.DataFrame(rel).to_csv(S+'/work/reliability.csv',index=False);print(pd.DataFrame(rel).pivot(index='bin',columns='model',values='share_ok').round(2))
json.dump({k:{kk:np.asarray(vv).tolist() for kk,vv in v.items()} for k,v in P.items()},open(S+'/work/erroran_pred.json','w'))
