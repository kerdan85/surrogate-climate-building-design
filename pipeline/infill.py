"""Infill designs (reviewer comment 4): after a first surrogate/NSGA-II pass on the 128 Sobol designs, 72 further designs are
placed in the near-optimal regions. Candidates from all cities and climates are pooled and clustered (k-means in the
normalised design space); the candidate nearest each cluster centre is added, with its own system type (mech or nv)."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np
from sklearn.cluster import KMeans
from optimise import decode,LO,HI,S
O=json.load(open(S+'/work/opt.json'))['res'];X=[]
for c,v in O.items():
    for k,xx in v['cand'].items(): X+=xx[:8]
X=np.unique(np.array(X),axis=0);Z=(X-LO)/(HI-LO)
km=KMeans(72,n_init=10,random_state=0).fit(Z);pick=[int(np.argmin(((Z-cc)**2).sum(1))) for cc in km.cluster_centers_]
D=decode(X[pick]);out=[]
for i,(_,r) in enumerate(D.iterrows()):
    d=dict(wwr=float(r.wwr),setpoint=float(r.setpoint),wall=r.wall,lpd=float(r.lpd),orient=float(r.orient),ach=float(r.ach),glazing=r.glazing)
    out.append(dict(idx=128+i,d=d,mode='nv' if r.hvac=='nv' else 'mech'))
json.dump(out,open(S+'/work/infill.json','w'),indent=1);print(len(X),'candidates ->',len(out),'infill;',sum(o['mode']=='nv' for o in out),'nv')
