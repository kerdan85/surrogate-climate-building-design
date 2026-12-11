"""R2 (reviewer 4, comment 7): cost of a surrogate evaluation and of an EnergyPlus run on the machine used.
Surrogate: batch prediction (five-member ensembles) and objective calculation for 12,000 random designs, as in one
NSGA-II search. EnergyPlus: wall time of the annual runs of sat_recheck.py, each on one core. Writes work/timing_r2.json."""
import sys,time,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,optimise as O
rng=np.random.default_rng(0);x=O.LO+(O.HI-O.LO)*rng.random((12000,8));d=O.decode(x);tp=[];tt=[]
for clim in [('CDMX','ssp585',2080),('HMO','current',2022),('GDL','ssp245',2050)]:
    t=time.perf_counter();pl,dis,li=O.pred(d,clim);t1=time.perf_counter();E,lc,ca=O.objectives(d,pl,li);t2=time.perf_counter()
    tp.append((t1-t)/len(d)*1e3);tt.append((t2-t)/len(d)*1e3)
ep=pd.read_csv('work/sat_recheck.csv').runtime_s
out=dict(surrogate_pred_ms=float(np.median(tp)),surrogate_pred_objectives_ms=float(np.median(tt)),energyplus_s_mean=float(ep.mean()),energyplus_s_median=float(ep.median()),
         energyplus_runs=int(len(ep)),evaluations=800640,core_days=float(800640*ep.mean()/86400),days_two_cores=float(800640*ep.mean()/86400/2))
json.dump(out,open('work/timing_r2.json','w'),indent=1);print(out)
