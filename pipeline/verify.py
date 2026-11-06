"""EnergyPlus verification: candidates per climate, then robust candidates across all climates."""
import sys,json,csv;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,model,econ
from optimise import decode,pred,objectives,LIMIT,EQ
from doe import CAL,S
from crosstest import ep,CLS
def job(a):
    c,lab,x,d,sc,y=a
    p=dict(model.BASE,**CAL);p.update(d);r=model.run(p,ep(c,sc,y));return dict(city=c,lab=lab,sc=sc,year=y,x=x,**{k:d[k] for k in('wwr','setpoint','wall','lpd','orient','ach','glazing','hvac')},cool_load=r['cool_load'],light=r['light'],equip=r['equip'],discomfort=r['discomfort'],disc_hot=r['disc_hot'])
def tab(R):
    d=pd.DataFrame(R);d['E']=[econ.elec(a,b,e,h) for a,b,e,h in zip(d.cool_load,d.light,d.equip,d.hvac)]
    d['lcc']=[econ.lcc(econ.capex(w,wl,g,h,l),E,h) for w,wl,g,h,l,E in zip(d.wwr,d.wall,d.glazing,d.hvac,d.lpd,d.E)]
    d['co2']=econ.lcca(np.array([econ.embodied(a,b,c) for a,b,c in zip(d.wwr,d.wall,d.glazing)]),d.E);return d
def J(d):
    g=d[d.discomfort<=LIMIT];flag=len(g)==0
    if flag: g=d[d.discomfort<=d.discomfort.min()*1.05]
    n=g[['lcc','co2']];n=(n-n.min())/(n.max()-n.min()+1e-9);return g.loc[np.sqrt((n**2).sum(1)).idxmin()],flag
if __name__=='__main__':
    O=json.load(open(S+'/work/opt.json'))['res'];J1=[]
    for c,v in O.items():
        for cl,xx in v['cand'].items():
            sc,y=cl.split('_');y=int(y);D=decode(np.array(xx)).to_dict('records')
            for i,d in enumerate(D): J1.append((c,cl,xx[i],d,sc,y))
    print(len(J1),flush=True)
    with mp.Pool(2) as P: R=P.map(job,J1,chunksize=2)
    T=tab(R);T.drop(columns='x').to_csv(S+'/work/verify1.csv',index=False)
    out={}
    for c,v in O.items():
        sel=[];flags=[];
        for cl in v['clims']:
            s,f=J(T[(T.city==c)&(T.lab==cl)]);sel.append(s.x);flags.append(bool(f))
        # robust: from pooled verified candidates choose 8 lowest worst-climate surrogate regret, then E+ across climates
        U=np.array([x for x in T[T.city==c].x]);U=np.unique(U,axis=0);du=decode(U)
        A=[]
        for sc,y in CLS:
            co,di,li=pred(du,(c,sc,y));E,lc,ca=objectives(du,co,li);A.append((lc,ca,di))
        lc=np.array([a[0] for a in A]);ca=np.array([a[1] for a in A]);di=np.array([a[2] for a in A])
        rg=[]
        for k in range(len(CLS)):
            f=di[k]<=LIMIT
            if f.sum()==0:f=di[k]<=np.percentile(di[k],10)
            rg.append(0.5*(lc[k]/lc[k][f].min()-1)+0.5*(ca[k]/ca[k][f].min()-1))
        rg=np.array(rg);pen=rg.max(0)+np.clip(di.max(0)/LIMIT-1,0,None)
        top=np.argsort(pen)[:8];J2=[(c,f'r{i}',U[i].tolist(),du.iloc[i].to_dict(),sc,y) for i in top for sc,y in CLS]
        with mp.Pool(2) as P: R2=P.map(job,J2,chunksize=2)
        T2=tab(R2);T2['clim']=T2.sc+'_'+T2.year.astype(str)
        own=T[T.city==c];best={}
        for cl in v['clims']:
            s,_=J(own[own.lab==cl]);best[cl]=(s.lcc,s.co2)
        T2['reg']=[0.5*(a/best[k][0]-1)+0.5*(b/best[k][1]-1) for a,b,k in zip(T2.lcc,T2.co2,T2.clim)]
        g=T2.groupby('lab').agg(maxreg=('reg','max'),maxdis=('discomfort','max'));g['pen']=g.maxreg+np.clip(g.maxdis/LIMIT-1,0,None);bl=g.pen.idxmin()
        out[c]=dict(clims=v['clims'],selected=sel,flags=flags,robust=T2[T2.lab==bl].x.iloc[0],robust_stats=g.loc[bl].to_dict());print(c,flags,g.loc[bl].round(3).to_dict(),flush=True)
    json.dump(out,open(S+'/work/opt_verified.json','w'))
