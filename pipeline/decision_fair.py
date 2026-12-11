"""R1 decision test with equal-effort surrogates (reviewer comment 6). Each surrogate drives its own NSGA-II search
(3 seeds x 36 city-climate cases). Its compromise selection is simulated in EnergyPlus, and its 15 best-ranked
near-optimal candidates (seed 1) join a common candidate pool, which is simulated once so that every surrogate can be
scored on the designs proposed by all of them (erroran.py)."""
import sys,json,pickle,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from verify import job,tab,CLS,S
LAB=['general','reference','city','xgb','gp']
def models_for(lab,c,F):
    if lab=='general': return {m:O.M0[m] for m in ('mech','nv')}
    if lab=='city': return {m:F[m]['city_'+c] for m in ('mech','nv')}
    return {m:F[m][lab] for m in ('mech','nv')}
if __name__=='__main__':
    F=pickle.load(open(S+'/work/models_fair.pkl','rb'));O.M0=dict(O.M);sel=[];cand={}
    JF=S+'/work/cand_jobs.pkl'
    if os.path.exists(JF): sel,J=pickle.load(open(JF,'rb'))
    else:
        for lab in LAB:
            for c in ['CDMX','GDL','CUE','HMO']:
                O.M.clear();O.M.update(models_for(lab,c,F))
                for sc,y in CLS:
                    for seed in (1,2,3):
                        r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=seed,verbose=False);i=O.select(r.F);x=r.X[i]
                        sel.append((c,f'{lab}|{seed}',x.tolist(),O.decode(x[None]).iloc[0].to_dict(),sc,y))
                        if seed==1:
                            for xx in r.X[O.rank(r.F)[:15]]:
                                key=(c,sc,y,tuple(np.round(xx,4)));cand.setdefault(key,set()).add(lab)
                print(lab,c,flush=True)
        J=[(c,'|'.join(sorted(v)),list(k),O.decode(np.array(k)[None]).iloc[0].to_dict(),sc,y) for (c,sc,y,k),v in cand.items()]
        pickle.dump((sel,J),open(JF,'wb'))
    if not os.path.exists(S+'/work/decision_fair.csv'):
        with mp.Pool(2) as P: R=P.map(job,sel,chunksize=2)
        T=tab(R).drop(columns='x');T[['model','seed']]=T.lab.str.split('|',expand=True);T.to_csv(S+'/work/decision_fair.csv',index=False)
    T=pd.read_csv(S+'/work/decision_fair.csv');T['br']=T.discomfort>O.LIMIT;print(T.groupby('model').agg(br=('br','sum'),n=('br','size'),lcc=('lcc','mean'),co2=('co2','mean')).round(0),flush=True)
    print(len(J),'pooled candidates',flush=True)
    # pooled candidates are simulated in chunks that are saved as they finish, so the step can resume
    CD=S+'/work/cand_chunks';os.makedirs(CD,exist_ok=True);n=200
    for k in range(0,len(J),n):
        f=f'{CD}/c{k:05d}.pkl'
        if os.path.exists(f): continue
        with mp.Pool(2) as P: R=P.map(job,J[k:k+n],chunksize=2)
        pickle.dump(R,open(f,'wb'));print('chunk',k,flush=True)
    R=sum([pickle.load(open(f'{CD}/c{k:05d}.pkl','rb')) for k in range(0,len(J),n)],[])
    C=tab(R);C['x']=[json.dumps([float(v) for v in a]) for a in C.x];C.to_csv(S+'/work/cand_fair.csv',index=False)
