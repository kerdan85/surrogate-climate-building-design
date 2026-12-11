"""Design of experiments (R1): 128 Sobol designs x 36 climates, plus infill designs near the optima (work/infill.json). Resumable."""
import sys,json,os,csv;sys.path.insert(0,'pipeline')
import numpy as np,model,multiprocessing as mp
from scipy.stats import qmc
S=model.S
c=json.load(open(S+'/work/calib2.json'));CAL=dict(c['fixed'],**dict(zip(c['keys'],c['results'][0][0])))
CITIES=['CDMX','GDL','CUE','HMO'];SC=['ssp126','ssp245','ssp370','ssp585']
CL=[(k,'current',2022,f'{S}/work/epw/base/{k}.epw') for k in CITIES]+[(k,s,y,f'{S}/work/epw/future/{k}_{s}_{y}.epw') for k in CITIES for s in SC for y in (2050,2080)]
WALLS=['none','code','sota'];GL=['single','double','triple']
COLS=['idx','city','sc','year','mode','wwr','setpoint','wall','lpd','orient','ach','glazing']+model.REC
def sample(n,seed):
    u=qmc.Sobol(7,seed=seed).random(n)
    return [dict(wwr=20+70*x[0],setpoint=22+4*x[1],wall=WALLS[int(x[2]*3)],lpd=3+5*x[3],orient=360*x[4],ach=0.1+1.4*x[5],glazing=GL[int(x[6]*3)]) for x in u]
def designs():
    D=[(i,d,'nv' if i%3==0 else 'mech') for i,d in enumerate(sample(128,11))]
    f=S+'/work/infill.json'
    if os.path.exists(f): D+=[(int(a['idx']),a['d'],a['mode']) for a in json.load(open(f))]
    return D
def job(a):
    idx,cl,mode,d=a
    p=dict(model.BASE,**CAL);p.update(d);p['hvac']='chiller' if mode=='mech' else 'nv'
    r=model.record(model.run(p,cl[3]),p['hvac'])
    return [idx,cl[0],cl[1],cl[2],mode]+[d[k] for k in ('wwr','setpoint','wall','lpd','orient','ach','glazing')]+[r[k] for k in model.REC]
if __name__=='__main__':
    out=S+'/work/doe.csv';done=set()
    if os.path.exists(out):
        for r in csv.reader(open(out)):
            if r and r[0]!='idx': done.add((r[0],r[1],r[2],r[3],r[4]))
    else: open(out,'w').write(','.join(COLS)+'\n')
    J=[(i,cl,m,d) for cl in CL for i,d,m in designs() if (str(i),cl[0],cl[1],str(cl[2]),m) not in done]
    print(len(J),'to run',flush=True)
    rng=np.random.default_rng(3);rng.shuffle(J)
    with mp.Pool(2) as P,open(out,'a',newline='') as f:
        w=csv.writer(f)
        for k,r in enumerate(P.imap_unordered(job,J,chunksize=2)):
            w.writerow(r);f.flush()
            if k%200==0: print(k,flush=True)
    print('DONE',flush=True)
