"""R1, reviewer comment 8. (a) Sensitivity of the regret-based robust choice to the weight on exceeding the thermal
discomfort limit (EnergyPlus shortlist results). (b) Direct robust optimisation: NSGA-II with the tuned surrogate over all
nine climates at once, minimising worst-case LCC and worst-case carbon subject to thermal discomfort <= 195 h in every
climate (and, as a variant, the climate-mean objectives). Compromise designs are simulated in EnergyPlus in all climates."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from verify import job,tab,CLS,S,ideal,regret,LIMIT
class RP(Problem):
    def __init__(s,city,agg): s.c=city;s.agg=agg;super().__init__(n_var=8,n_obj=2,n_ieq_constr=1,xl=O.LO,xu=O.HI)
    def _evaluate(s,x,out,*a,**k):
        d=O.decode(x);L=[];C=[];D=[]
        for sc,y in CLS:
            pl,dis,li=O.pred(d,(s.c,sc,y));E,lc,ca=O.objectives(d,pl,li);L.append(lc);C.append(ca);D.append(dis)
        L,C,D=np.array(L),np.array(C),np.array(D);f=np.max if s.agg=='max' else np.mean
        out['F']=np.c_[f(L,0)/1e6,f(C,0)/1e6];out['G']=(D.max(0)-LIMIT)[:,None]
def knee(F):
    n=(F-F.min(0))/(np.ptp(F,0)+1e-9);return int(np.argmin(np.sqrt((n**2).sum(1))))
if __name__=='__main__':
    V=json.load(open(S+'/work/opt_verified.json'));rows=[];J=[]
    for c in V:
        sh=pd.read_csv(S+f'/work/robust_shortlist_{c}.csv');T1=pd.read_csv(S+'/work/verify1.csv');T1=T1[T1.city==c].assign(clim=lambda q:q.lab)
        best=ideal(pd.concat([T1,sh]));sh['reg']=regret(sh,best)
        g=sh.groupby('lab').agg(maxreg=('reg','max'),maxdis=('discomfort','max'),meanlcc=('lcc','mean'),meanco2=('co2','mean'))
        for w in (0.25,0.5,1,2,5,1e6):
            pen=g.maxreg+w*np.clip(g.maxdis/LIMIT-1,0,None);b=pen.idxmin();rows.append(dict(city=c,w=w,choice=b,maxreg=g.maxreg[b],maxdis=g.maxdis[b],lcc=g.meanlcc[b]/1e6,co2=g.meanco2[b]/1e6))
        for agg in ('max','mean'):
            r=minimize(RP(c,agg),NSGA2(pop_size=120),('n_gen',100),seed=1,verbose=False)
            if r.X is None: print(c,agg,'no feasible design');continue
            x=r.X[knee(r.F)];d=O.decode(x[None]).iloc[0].to_dict()
            for sc,y in CLS: J.append((c,f'direct_{agg}',x.tolist(),d,sc,y))
        print(c,flush=True)
    pd.DataFrame(rows).to_csv(S+'/work/robust_weights.csv',index=False);print(pd.DataFrame(rows).round(3).to_string())
    with mp.Pool(2) as P: R=P.map(job,J,chunksize=2)
    T=tab(R);T['clim']=T.sc+'_'+T.year.astype(str);T.drop(columns='x').to_csv(S+'/work/robust_direct.csv',index=False)
    print(T.groupby(['city','lab']).agg(lcc=('lcc','mean'),co2=('co2','mean'),maxdis=('discomfort','max'),hv=('hvac','first')).round(1))
