"""Revision calibration. Target = net monthly bills + campus PV credited to the meter (gross demand).
Stage 1: Sobol screening of 11 inputs and standardised regression coefficients (identifiability).
Stage 2: Sobol + local refinement of the influential inputs; non-influential inputs fixed at nominal values.
Outputs every acceptable set (ASHRAE G14 monthly: CVRMSE<=15%, |NMBE|<=5%) and a split-month cross-validation."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,model,pv,multiprocessing as mp
from scipy.stats import qmc
S=model.S;EPW=S+'/work/epw/base/CDMX.epw'
NET=np.array([31841.83,31025.95,51452.73,36901.08,40938.94,32034.24,24252.01,24493.61,23808.14,24229.75,25387.38,26715.52])
B={'lpd':(4,12),'epd':(1,15),'ebase':(0.1,0.6),'occ':(0.01,0.1),'fin':(0.35,1.0),'ach':(0.1,0.6),'oa':(5,10),'winter':(0.5,1.0),'summer':(0.4,1.0),'autumn':(0.4,1.0),'sat':(0.2,0.8)}
NOM={'lpd':8,'epd':8,'ebase':0.3,'occ':0.05,'fin':0.7,'ach':0.35,'oa':7.5,'winter':0.75,'summer':0.7,'autumn':0.7,'sat':0.5}
def metrics(s,m): return float(np.sqrt(((m-s)**2).sum()/11)/m.mean()*100),float((m-s).sum()/m.sum()*100)
def f(p):
    r=model.run(dict(model.BASE,**p),EPW);return np.array(r['monthly'])/1e3,r
def sim(P):
    with mp.Pool(2) as pool: return pool.map(f,P,chunksize=2)
if __name__=='__main__':
    PV=pv.monthly(EPW)/1e3;M=NET/1e3+PV
    K=list(B);lo=np.array([B[k][0] for k in K]);hi=np.array([B[k][1] for k in K])
    X1=qmc.scale(qmc.Sobol(len(K),seed=7).random(256),lo,hi);P1=[dict(zip(K,x)) for x in X1];R1=sim(P1)
    Y=np.array([r[0] for r in R1]);Z=(X1-X1.mean(0))/X1.std(0)
    src={}
    for j in range(12):
        y=(Y[:,j]-Y[:,j].mean())/Y[:,j].std();b=np.linalg.lstsq(np.c_[np.ones(len(Z)),Z],y,rcond=None)[0][1:];src[j]=b
    S2=np.mean([src[j]**2 for j in range(12)],0);imp=dict(zip(K,S2.round(4)))
    keep=[k for k in K if imp[k]>=0.01];print('importance',imp,'keep',keep,flush=True)
    c1=[metrics(y,M) for y in Y]
    # stage 2
    lo2=np.array([B[k][0] for k in keep]);hi2=np.array([B[k][1] for k in keep])
    X2=qmc.scale(qmc.Sobol(len(keep),seed=11).random(256),lo2,hi2)
    P2=[dict(NOM,**dict(zip(keep,x))) for x in X2];R2=sim(P2)
    allP=P2;allR=R2;cv=[metrics(r[0],M) for r in R2]
    best=np.argmin([c[0] for c in cv]);xb=np.array([P2[best][k] for k in keep]);rng=np.random.default_rng(1)
    X3=np.clip(xb+rng.normal(0,0.06,(96,len(keep)))*(hi2-lo2),lo2,hi2);P3=[dict(NOM,**dict(zip(keep,x))) for x in X3];R3=sim(P3)
    allP+=P3;allR+=R3;cv+=[metrics(r[0],M) for r in R3]
    order=np.argsort([c[0] for c in cv])
    acc=[int(i) for i in order if cv[i][0]<=15 and abs(cv[i][1])<=5]
    # split-month cross-validation: choose the best set on 8 months, test on the 4 held out (3 folds)
    Ysim=np.array([r[0] for r in allR]);folds=[[0,3,6,9],[1,4,7,10],[2,5,8,11]];cvres=[]
    for fo in folds:
        tr=[i for i in range(12) if i not in fo]
        e=[np.sqrt(((Ysim[:,tr]-M[tr])**2).mean(1))/M[tr].mean()*100][0];b=int(np.argmin(e))
        te=float(np.sqrt(((Ysim[b,fo]-M[fo])**2).mean())/M[fo].mean()*100);cvres.append(dict(test_months=fo,train_cvrmse=float(e[b]),test_cvrmse=te,test_nmbe=float((M[fo]-Ysim[b,fo]).sum()/M[fo].sum()*100)))
    out=dict(keys=keep,fixed={k:NOM[k] for k in K if k not in keep},importance=imp,net=NET.tolist(),pv=PV.tolist(),target=M.tolist(),
             results=[[ [allP[i][k] for k in keep],Ysim[i].tolist(),cv[i][0],cv[i][1],{k:v for k,v in allR[i][1].items() if k!='monthly'} ] for i in order[:40]],
             n_acceptable=len(acc),acceptable=[[allP[i][k] for k in keep]+[cv[i][0],cv[i][1]] for i in acc],cv_split=cvres,stage1_best=float(min(c[0] for c in c1)))
    json.dump(out,open(S+'/work/calib2.json','w'),indent=1)
    for i in order[:5]: print(round(cv[i][0],1),round(cv[i][1],1),{k:round(allP[i][k],2) for k in keep},flush=True)
    print('acceptable',len(acc),'split',[(round(c['train_cvrmse'],1),round(c['test_cvrmse'],1)) for c in cvres]);print(np.round(Ysim[order[0]],1));print(M.round(1))
