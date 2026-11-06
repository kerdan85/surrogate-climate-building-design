import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,model,multiprocessing as mp
from scipy.stats import qmc
S=model.S;EPW=S+'/work/epw/base/CDMX.epw'
m=np.array([31841.83,31025.95,51452.73,36901.08,40938.94,32034.24,24252.01,24493.61,23808.14,24229.75,25387.38,26715.52])/1e3
B={'lpd':(2,8),'epd':(0.5,5),'occ':(0.01,0.1),'fin':(0.35,1.0),'ach':(0.1,0.6),'oa':(5,10),'winter':(0.5,1.0),'summer':(0.4,1.0),'autumn':(0.4,1.0),'sat':(0.2,0.8)}
K=list(B);lo=np.array([B[k][0] for k in K]);hi=np.array([B[k][1] for k in K])
def f(x):
    p=dict(model.BASE,**dict(zip(K,x)));r=model.run(p,EPW);s=np.array(r['monthly'])/1e3
    return x.tolist(),s.tolist(),float(np.sqrt(((m-s)**2).sum()/11)/m.mean()*100),float((m-s).sum()/m.sum()*100),r['cool_el'],r['light'],r['equip'],r['discomfort']
if __name__=='__main__':
    X=qmc.scale(qmc.Sobol(len(K),seed=7).random(128),lo,hi)
    with mp.Pool(2) as P: R=P.map(f,X,chunksize=4)
    # local refinement around best
    R.sort(key=lambda r:r[2]);best=np.array(R[0][0])
    rng=np.random.default_rng(1);X2=np.clip(best+rng.normal(0,0.08,(48,len(K)))*(hi-lo),lo,hi)
    with mp.Pool(2) as P: R+=P.map(f,X2,chunksize=4)
    R.sort(key=lambda r:r[2])
    json.dump(dict(keys=K,results=R[:20],measured=m.tolist()),open(S+'/work/calib.json','w'))
    for r in R[:5]: print(round(r[2],1),round(r[3],1),dict(zip(K,np.round(r[0],2))),[round(x) for x in r[4:7]],round(r[7]))
    print(np.round(R[0][1],1));print(m.round(1))
