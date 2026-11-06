"""Repeats the decision test with two further NSGA-II seeds for all three surrogates (seed 1 is in decision.csv)."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF,WhiteKernel,ConstantKernel as CK
from sklearn.compose import TransformedTargetRegressor as TT
from surrogate import X,Yt,mk,S
from verify import job,tab,CLS
if __name__=='__main__':
    H=json.load(open(S+'/work/compare.json'))['hp'];df=pd.read_csv(S+'/work/doe.csv');tid=set(json.load(open(S+'/work/test_ids.json')));gen=dict(O.M);gp={};J=[];CT=['CDMX','GDL','CUE','HMO']
    for mode in ['mech','nv']:
        d=df[(df['mode']==mode)&(~df.idx.isin(tid))].reset_index(drop=True);gp[mode]=dict(ens=[TT(regressor=make_pipeline(StandardScaler(),GP(CK(1.)*RBF(np.ones(17)*3,(1e-1,1e3))+WhiteKernel(1e-2,(1e-6,1)),random_state=0)),transformer=StandardScaler()).fit(X(d,O.CL),Yt(d,mode))]);print('gp',mode,flush=True)
    for c in CT:
        cm={}
        for mode in ['mech','nv']:
            d=df[(df['mode']==mode)&(df.city==c)&(~df.idx.isin(tid))].reset_index(drop=True);XX=X(d,O.CL);YY=Yt(d,mode);cm[mode]=dict(ens=[mk(**H[mode][c]['hp'],seed=s).fit(XX,YY) for s in range(5)])
        for lab,ms in (('general',gen),('city',cm),('gp',gp)):
            O.M.clear();O.M.update(ms)
            for seed in (2,3):
                for sc,y in CLS:
                    r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=seed,verbose=False);x=r.X[O.select(r.F)];J.append((c,f'{lab}|{seed}',x.tolist(),O.decode(x[None]).iloc[0].to_dict(),sc,y))
        print(c,flush=True)
    with mp.Pool(2) as P: R=P.map(job,J,chunksize=2)
    T=tab(R).drop(columns='x');T[['model','seed']]=T.lab.str.split('|',expand=True);T.to_csv(S+'/work/decision_seeds.csv',index=False)
    T['br']=T.discomfort>O.LIMIT;print(T.groupby(['model','seed']).br.sum())
