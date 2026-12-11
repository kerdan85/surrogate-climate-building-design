"""R1 EnergyPlus sensitivity runs.
(1) calibration equifinality (comment 1): eight acceptable parameter sets spread over the acceptable region (k-means)
    plus the best set; the 15 verified near-optimal candidates of every Mexico City climate and the as-built design are
    re-simulated with each set, to test whether the selected design changes.
(3) alternative future weather (comment 3): as-built, base-climate selection, own-climate selection and robust design of
    every city in SSP2-4.5 and SSP5-8.5 2080, with 'stretch' and 'uhi' weather."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,model,econ
from sklearn.cluster import KMeans
from optimise import decode
from verify import tab,J as pick,S
from crosstest import AS,ep
c2=json.load(open(S+'/work/calib2.json'));K=c2['keys'];A=np.array(c2['acceptable'])[:,:len(K)]
def job(a):
    city,lab,d,epw,cal,meta=a
    p=dict(model.BASE,**cal);p.update(d);r=model.record(model.run(p,epw),d['hvac'])
    return dict(city=city,lab=lab,x=None,**{k:d[k] for k in('wwr','setpoint','wall','lpd','orient','ach','glazing','hvac')},**r,**meta)
if __name__=='__main__':
    Z=(A-A.min(0))/(np.ptp(A,0)+1e-9);km=KMeans(8,n_init=10,random_state=0).fit(Z);idx=[0]+[int(np.argmin(((Z-cc)**2).sum(1))) for cc in km.cluster_centers_]
    sets=[dict(c2['fixed'],**dict(zip(K,A[i]))) for i in dict.fromkeys(idx)]
    json.dump(sets,open(S+'/work/calib_sets.json','w'),indent=1)
    T=pd.read_csv(S+'/work/verify1.csv');T=T[T.city=='CDMX'];Jb=[]
    for k,cal in enumerate(sets):
        for cl,g in T.groupby('lab'):
            sc,y=cl.split('_');y=int(y)
            for _,r in g.iterrows():
                d={q:r[q] for q in('wwr','setpoint','wall','lpd','orient','ach','glazing','hvac')}
                Jb.append(('CDMX',cl,d,ep('CDMX',sc,y),cal,dict(cal=k,sc=sc,year=y,cand=int(_))))
            Jb.append(('CDMX',cl,dict(AS,lpd=cal['lpd'],ach=cal['ach']),ep('CDMX',sc,y),cal,dict(cal=k,sc=sc,year=y,cand=-1)))
    print(len(Jb),'calibration runs',flush=True)
    with mp.Pool(2) as P: R=P.map(job,Jb,chunksize=4)
    tab(R).drop(columns='x').to_csv(S+'/work/calib_prop.csv',index=False)
    # alternative weather
    V=json.load(open(S+'/work/opt_verified.json'));from doe import CAL;Jw=[]
    for c,v in V.items():
        D=decode(np.array(v['selected']+[v['robust']]));labs=v['clims']+['robust']
        for sc in ('ssp245','ssp585'):
            own=f'{sc}_2080';ds={'asbuilt':AS,'current_2022':D.iloc[0].to_dict(),own:D.iloc[labs.index(own)].to_dict(),'robust':D.iloc[-1].to_dict()}
            for lab,d in ds.items():
                for var in ('shift','stretch','uhi'):
                    epw=ep(c,sc,2080) if var=='shift' else f'{S}/work/epw/alt/{c}_{sc}_2080_{var}.epw'
                    Jw.append((c,lab,d,epw,CAL,dict(sc=sc,year=2080,weather=var)))
    print(len(Jw),'weather runs',flush=True)
    with mp.Pool(2) as P: R=P.map(job,Jw,chunksize=2)
    W=tab(R).drop(columns='x');W.to_csv(S+'/work/weather_alt.csv',index=False)
    print(W.pivot_table(index=['city','sc','lab'],columns='weather',values='discomfort').round(0).to_string())
