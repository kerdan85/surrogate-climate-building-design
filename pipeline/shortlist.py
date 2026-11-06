"""Re-runs the eight-candidate robust shortlist per city and saves all runs to work/robust_shortlist.csv (verify.py kept them only in memory)."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp
from optimise import decode,pred,objectives,LIMIT
from verify import job,tab,J,CLS,S
if __name__=='__main__':
    O=json.load(open(S+'/work/opt.json'))['res'];V=json.load(open(S+'/work/opt_verified.json'));T1=pd.read_csv(S+'/work/verify1.csv');J1=[]
    for c,v in O.items():
        for cl,xx in v['cand'].items():
            for x in xx: J1.append(x)
    T1['x']=J1;A=[]
    for c,v in O.items():
        U=np.unique(np.array(list(T1[T1.city==c].x)),axis=0);du=decode(U);B=[]
        for sc,y in CLS:
            co,di,li=pred(du,(c,sc,y));E,lc,ca=objectives(du,co,li);B.append((lc,ca,di))
        lc=np.array([a[0] for a in B]);ca=np.array([a[1] for a in B]);di=np.array([a[2] for a in B]);rg=[]
        for k in range(len(CLS)):
            f=di[k]<=LIMIT
            if f.sum()==0:f=di[k]<=np.percentile(di[k],10)
            rg.append(0.5*(lc[k]/lc[k][f].min()-1)+0.5*(ca[k]/ca[k][f].min()-1))
        pen=np.array(rg).max(0)+np.clip(di.max(0)/LIMIT-1,0,None);top=np.argsort(pen)[:8]
        Jb=[(c,f'r{i}',U[i].tolist(),du.iloc[i].to_dict(),sc,y) for i in top for sc,y in CLS]
        with mp.Pool(2) as P: R=P.map(job,Jb,chunksize=2)
        T=tab(R);T['clim']=T.sc+'_'+T.year.astype(str);own=T1[T1.city==c];best={}
        for cl in v['clims']:
            s,_=J(own[own.lab==cl]);best[cl]=(s.lcc,s.co2)
        T['reg']=[0.5*(a/best[k][0]-1)+0.5*(b/best[k][1]-1) for a,b,k in zip(T.lcc,T.co2,T.clim)]
        g=T.groupby('lab').agg(maxreg=('reg','max'),maxdis=('discomfort','max'));g['pen']=g.maxreg+np.clip(g.maxdis/LIMIT-1,0,None);bl=g.pen.idxmin()
        print(c,'winner matches stored robust:',np.allclose(T[T.lab==bl].x.iloc[0],V[c]['robust']),g.round(3).to_dict('index'),flush=True);A.append(T.drop(columns='x'))
    pd.concat(A).to_csv(S+'/work/robust_shortlist.csv',index=False)
