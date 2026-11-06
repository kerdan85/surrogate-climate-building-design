"""Third arm of the decision test: NSGA-II driven by a Gaussian process surrogate trained on all cities, with surrogate-only selections simulated in EnergyPlus."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings,time;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF,WhiteKernel,ConstantKernel as CK
from sklearn.compose import TransformedTargetRegressor as TT
from surrogate import X,Yt,S
from verify import job,tab,CLS
if __name__=='__main__':
    df=pd.read_csv(S+'/work/doe.csv');tid=set(json.load(open(S+'/work/test_ids.json')));ms={};J=[]
    for mode in ['mech','nv']:
        d=df[(df['mode']==mode)&(~df.idx.isin(tid))].reset_index(drop=True);XX=X(d,O.CL);YY=Yt(d,mode)
        g=TT(regressor=make_pipeline(StandardScaler(),GP(CK(1.)*RBF(np.ones(17)*3,(1e-1,1e3))+WhiteKernel(1e-2,(1e-6,1)),random_state=0)),transformer=StandardScaler()).fit(XX,YY);ms[mode]=dict(ens=[g]);print(mode,flush=True)
    O.M.clear();O.M.update(ms)
    for c in ['CDMX','GDL','CUE','HMO']:
        t=time.time()
        for sc,y in CLS:
            r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=1,verbose=False);x=r.X[O.select(r.F)];J.append((c,'gp',x.tolist(),O.decode(x[None]).iloc[0].to_dict(),sc,y))
        print(c,round(time.time()-t),flush=True)
    with mp.Pool(2) as P: R=P.map(job,J,chunksize=2)
    T=tab(R).drop(columns='x');A=pd.read_csv(S+'/work/decision.csv');A=A[A.lab!='gp'];pd.concat([A,T]).to_csv(S+'/work/decision.csv',index=False)
    Z=pd.read_csv(S+'/work/decision.csv');Z['br']=Z.discomfort>O.LIMIT;print(Z.groupby('lab').agg(br=('br','sum'),n=('br','size'),lcc=('lcc','mean'),co2=('co2','mean'),dis=('discomfort','mean')).round(0));print(Z.groupby(['city','lab']).agg(br=('br','sum'),lcc=('lcc','mean'),co2=('co2','mean'),mech=('hvac',lambda s:(s!='nv').sum())).round(0))
