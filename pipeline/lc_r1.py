"""R1, reviewer comment 4: learning curves over a wider range. The tuned general MLP is retrained on growing subsets of
the Sobol designs (16 to all) and on Sobol plus infill designs, and scored on the unseen test designs and on the
EnergyPlus-verified near-optimal candidate pool (cand_fair.csv)."""
import sys,json,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from surrogate import X,Yt,Yi,mk,S
df=pd.read_csv(S+'/work/doe.csv');cl=pickle.load(open(S+'/work/clim.pkl','rb'));tid=set(json.load(open(S+'/work/test_ids.json')));M=pickle.load(open(S+'/work/models.pkl','rb'))
C=pd.read_csv(S+'/work/cand_fair.csv');C['mode']=np.where(C.hvac=='nv','nv','mech');rng=np.random.default_rng(5);rows=[]
for mode in ['mech','nv']:
    d=df[df['mode']==mode].reset_index(drop=True);XX=X(d,cl);YY=Yt(d,mode);te=d.idx.isin(tid).values;A=Yi(YY[te],mode)
    Cm=C[C['mode']==mode].reset_index(drop=True);XC=X(Cm,cl);dc=Cm.discomfort.values
    sob=np.array(sorted(set(d.idx[(d.idx<128)&~te])));inf=np.array(sorted(set(d.idx[(d.idx>=128)&~te])))
    sets=[(f'sobol_{n}',rng.choice(sob,min(n,len(sob)),replace=False)) for n in (16,32,48,64,80)]+[('sobol_all',sob),('sobol_all+infill',np.r_[sob,inf])]
    for lab,ids in sets:
        tr=d.idx.isin(ids).values;ens=[mk(**M[mode]['hp'],seed=s).fit(XX[tr],YY[tr]) for s in range(3)]
        P=Yi(np.mean([m.predict(XX[te]) for m in ens],0),mode);PC=Yi(np.mean([m.predict(XC) for m in ens],0),mode)
        j=1 if mode=='mech' else 0;r=dict(mode=mode,set=lab,n_designs=len(ids),n_sims=int(tr.sum()),dis_mae_unseen=float(np.abs(P[:,j]-A[:,j]).mean()),dis_mae_cand=float(np.abs(PC[:,j]-dc).mean()),acc_cand=float(((PC[:,j]<=195)==(dc<=195)).mean()))
        if mode=='mech': r.update(cool_cv_unseen=float(np.sqrt(((P[:,0]-A[:,0])**2).mean())/A[:,0].mean()*100),ech_cv_unseen=float(np.sqrt(((P[:,3]-A[:,3])**2).mean())/A[:,3].mean()*100),ech_cv_cand=float(np.sqrt(((PC[:,3]-Cm.E_ch)**2).mean())/Cm.E_ch.mean()*100))
        rows.append(r);print(r,flush=True)
pd.DataFrame(rows).to_csv(S+'/work/lc_r1.csv',index=False)
