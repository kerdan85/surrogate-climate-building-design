"""Decision-level comparison: NSGA-II with the general surrogate vs with city-specific surrogates; each surrogate-only selection is simulated in EnergyPlus."""
import sys,json,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O,model
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from surrogate import X,Yt,mk,S
from verify import job,tab,CLS
if __name__=='__main__':
    H=json.load(open(S+'/work/compare.json'))['hp'];df=pd.read_csv(S+'/work/doe.csv');cl=O.CL;tid=set(json.load(open(S+'/work/test_ids.json')));gen=dict(O.M);Op=json.load(open(S+'/work/opt.json'))['res'];J=[]
    for c in ['CDMX','GDL','CUE','HMO']:
        ms={}
        for mode in ['mech','nv']:
            d=df[(df['mode']==mode)&(df.city==c)&(~df.idx.isin(tid))].reset_index(drop=True);XX=X(d,cl);YY=Yt(d,mode);ms[mode]=dict(ens=[mk(**H[mode][c]['hp'],seed=s).fit(XX,YY) for s in range(5)])
        O.M.clear();O.M.update(ms)
        for sc,y in CLS:
            r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=1,verbose=False);i=O.select(r.F);x=r.X[i];d=O.decode(x[None]).iloc[0].to_dict();J.append((c,'city',x.tolist(),d,sc,y));Fp=float(r.F[i,2])
            kl=f'{sc}_{y}';F=np.array(Op[c]['pareto'][kl]['F']);Xg=np.array(Op[c]['pareto'][kl]['X']);g=O.select(F);dg=O.decode(Xg[g][None]).iloc[0].to_dict();J.append((c,'general',Xg[g].tolist(),dg,sc,y))
        print(c,flush=True)
    with mp.Pool(2) as P: R=P.map(job,J,chunksize=2)
    T=tab(R).drop(columns='x');T.to_csv(S+'/work/decision.csv',index=False)
    T['br']=T.discomfort>O.LIMIT;print(T.groupby('lab').agg(br=('br','sum'),n=('br','size'),lcc=('lcc','mean'),co2=('co2','mean'),dis=('discomfort','mean')));print(T.groupby(['city','lab']).agg(br=('br','sum'),lcc=('lcc','mean'),co2=('co2','mean')).round(0))
