"""Does hyperparameter tuning change decisions? NSGA-II with the untuned reference MLP (same data, ensemble and seeds as the tuned general MLP); surrogate-only selections simulated in EnergyPlus."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from surrogate import X,Yt,mk,S
from verify import job,tab,CLS
REF=dict(hidden=[64,64],alpha=1e-3,lr=1e-3,activation='relu',batch=128)
if __name__=='__main__':
    df=pd.read_csv(S+'/work/doe.csv');tid=set(json.load(open(S+'/work/test_ids.json')));ms={};J=[]
    for mode in ['mech','nv']:
        d=df[(df['mode']==mode)&(~df.idx.isin(tid))].reset_index(drop=True);XX=X(d,O.CL);YY=Yt(d,mode);ms[mode]=dict(ens=[mk(**REF,seed=s).fit(XX,YY) for s in range(5)])
    O.M.clear();O.M.update(ms)
    for c in ['CDMX','GDL','CUE','HMO']:
        for seed in (1,2,3):
            for sc,y in CLS:
                r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=seed,verbose=False);i=O.select(r.F);x=r.X[i];J.append((c,f'reference|{seed}',x.tolist(),O.decode(x[None]).iloc[0].to_dict(),sc,y))
        print(c,flush=True)
    with mp.Pool(2) as P: R=P.map(job,J,chunksize=2)
    T=tab(R).drop(columns='x');T[['model','seed']]=T.lab.str.split('|',expand=True);T.to_csv(S+'/work/decision_ref.csv',index=False)
    T['br']=T.discomfort>O.LIMIT;print(T.groupby('seed').br.sum(),T.groupby('city').br.sum(),T.lcc.mean(),T.co2.mean())
