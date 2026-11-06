"""EnergyPlus truth: every design x every climate, per city."""
import sys,json,os,csv;sys.path.insert(0,'pipeline')
import numpy as np,multiprocessing as mp,model
from optimise import decode
from doe import CAL,S
AS=dict(wwr=90,setpoint=23.0,wall='code',lpd=CAL['lpd'],orient=0,ach=CAL['ach'],glazing='double',hvac='chiller')
CLS=[('current',2022)]+[(s,y) for s in ['ssp126','ssp245','ssp370','ssp585'] for y in (2050,2080)]
def ep(c,sc,y): return f'{S}/work/epw/base/{c}.epw' if sc=='current' else f'{S}/work/epw/future/{c}_{sc}_{y}.epw'
def job(a):
    c,lab,d,sc,y,cal=a
    p=dict(model.BASE,**cal);p.update(d);r=model.run(p,ep(c,sc,y))
    return [c,lab,sc,y,d['wwr'],d['setpoint'],d['wall'],d['lpd'],d['orient'],d['ach'],d['glazing'],d['hvac'],r['cool_load'],r['light'],r['equip'],r['discomfort'],r['disc_hot']]
if __name__=='__main__':
    o=json.load(open(S+'/work/opt_verified.json'));J=[]
    for c,v in o.items():
        D=decode(np.array(v['selected']+[v['robust']])).to_dict('records');labs=v['clims']+['robust']
        for lab,d in zip(['asbuilt']+labs,[AS]+D):
            for sc,y in CLS: J.append((c,lab,d,sc,y,CAL))
    print(len(J),flush=True)
    with mp.Pool(2) as P,open(S+'/work/cross.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('city,design,sc,year,wwr,setpoint,wall,lpd,orient,ach,glazing,hvac,cool_load,light,equip,discomfort,disc_hot'.split(','))
        for r in P.imap_unordered(job,J,chunksize=2): w.writerow(r);f.flush()
    c=json.load(open(S+'/work/calib.json'));K=c['keys'];J=[]
    for i,rr in enumerate(c['results'][:5]):
        cal=dict(zip(K,rr[0]));d=dict(AS,lpd=cal['lpd'],ach=cal['ach'])
        for sc,y in CLS: J.append(('CDMX',f'cal{i}',d,sc,y,cal))
    with mp.Pool(2) as P,open(S+'/work/calens.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('city,design,sc,year,wwr,setpoint,wall,lpd,orient,ach,glazing,hvac,cool_load,light,equip,discomfort,disc_hot'.split(','))
        for r in P.imap_unordered(job,J): w.writerow(r);f.flush()
    print('DONE')
