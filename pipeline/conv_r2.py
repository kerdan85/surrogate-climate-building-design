"""R2 (reviewer 4, comment 3): convergence of the surrogate-based NSGA-II searches. Re-runs the 36 searches of
optimise.py (tuned general network, seed 1, 120 individuals x 100 generations) recording the population at every
generation, and computes the hypervolume of the compliant (thermal discomfort <= 195 h) non-dominated set in
normalised life-cycle cost and carbon. Four cases (each city, SSP5-8.5 2080) are also run for 300 generations.
Writes work/conv_r2.csv (one row per case and generation) and work/conv_long_r2.csv."""
import sys,json,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from verify import CLS,S
class Rec(Callback):
    def __init__(s): super().__init__();s.F=[]
    def notify(s,algorithm): s.F.append(algorithm.pop.get('F').copy())
def front(F):
    f=F[F[:,2]<=O.LIMIT][:,:2]
    if len(f)==0: return f
    return f[NonDominatedSorting().do(f,only_non_dominated_front=True)]
def hv_series(Fs,ref_front):
    lo=ref_front.min(0);hi=ref_front.max(0);rng=np.where(hi-lo>1e-12,hi-lo,1.0);ind=HV(ref_point=np.array([1.1,1.1]))
    out=[]
    for F in Fs:
        f=front(F)
        out.append(float(ind(np.clip((f-lo)/rng,-10,1.1))) if len(f) else 0.0)
    return out
def run(c,sc,y,ngen,seed=1):
    cb=Rec();r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',ngen),seed=seed,verbose=False,callback=cb);return r,cb.F
def run100(a):
    c,sc,y=a;r,Fs=run(c,sc,y,100);return c,sc,y,r.F,Fs
def run300(c):
    r,Fs=run(c,'ssp585',2080,300);return c,r.F,Fs
if __name__=='__main__':
    import multiprocessing as mp
    opt=json.load(open(S+'/work/opt.json'))['res'];rows=[];chk=[]
    with mp.get_context('fork').Pool(2) as P: RES=P.map(run100,[(c,sc,y) for c in ['CDMX','GDL','CUE','HMO'] for sc,y in CLS],chunksize=1)
    with mp.get_context('fork').Pool(2) as P: LONG=P.map(run300,['CDMX','GDL','CUE','HMO'],chunksize=1)
    RES={(c,sc,y):(F,Fs) for c,sc,y,F,Fs in RES};LONG={c:(F,Fs) for c,F,Fs in LONG}
    class _R: pass
    for c in ['CDMX','GDL','CUE','HMO']:
        for sc,y in CLS:
            r=_R();r.F,Fs=RES[(c,sc,y)];k=f'{sc}_{y}'
            # reproduction check against the stored final population of optimise.py
            Fst=np.array(opt[c]['pareto'][k]['F']);chk.append(float(np.abs(np.sort(Fst,0)-np.sort(r.F,0)).max()) if Fst.shape==r.F.shape else np.nan)
            ref=front(Fs[-1])
            if len(ref)==0: ref=Fs[-1][:,:2]
            for g,(h,F) in enumerate(zip(hv_series(Fs,ref),Fs)):
                rows.append(dict(city=c,clim=k,gen=g+1,hv=h,n_front=len(front(F)),n_ok=int((F[:,2]<=O.LIMIT).sum())))
        print(c,'max abs diff vs stored final population',np.nanmax(chk[-9:]),flush=True)
    pd.DataFrame(rows).to_csv(S+'/work/conv_r2.csv',index=False)
    long=[]
    for c in ['CDMX','GDL','CUE','HMO']:
        F3=LONG[c][1];ref=front(F3[-1]);h=hv_series(F3,ref)
        nd=lambda F:F[NonDominatedSorting().do(F,only_non_dominated_front=True)]   # the non-dominated set, as returned by pymoo
        P1=nd(F3[99]);P3=nd(F3[-1]);a=P1[O.select(P1)];b=P3[O.select(P3)]
        long.append(dict(city=c,hv100=h[99],hv300=h[-1],ratio=h[99]/h[-1],d_lcc_pct=(a[0]/b[0]-1)*100,d_co2_pct=(a[1]/b[1]-1)*100,dis100=a[2],dis300=b[2]))
        print(long[-1],flush=True)
    pd.DataFrame(long).to_csv(S+'/work/conv_long_r2.csv',index=False);print('DONE')
