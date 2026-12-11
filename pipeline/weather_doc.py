"""R2 (reviewers 2 and 4): documentation of the future weather files.
(1) CMIP6 ensemble behind the monthly deltas of Guadalajara/Hermosillo (NCA) and Cuernavaca (SCA): number of models,
    multi-model median and 17th-83rd percentile range per month (same computation as make_weather.py), checked against
    work/epw/deltas.csv. Writes work/epw/cmip6_stats.csv.
(2) Heat statistics of every weather file used (base, delta-shift future, stretched and heat-island alternatives): hours
    above 30 and 35 C, 99th percentile, mean daily range, number of hot days (daily maximum above the base file's 95th
    percentile of daily maxima) and the longest run of consecutive hot days. Writes work/epw/weather_stats.csv."""
import glob,re,os,numpy as np,pandas as pd
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A=S+'/atlas/datasets-aggregated-regionally/data/CMIP6/CMIP6_tas_land/';SC=['ssp126','ssp245','ssp370','ssp585']
def load(model,sc):
    f=f'{A}CMIP6_{model}_{sc}_r1i1p1f1.csv'
    if not os.path.exists(f): fs=glob.glob(f'{A}CMIP6_{model}_{sc}_*.csv'); f=fs[0] if fs else None
    if not f: return None
    d=pd.read_csv(f,comment='#'); d['date']=pd.to_datetime(d['date']);return d
models=sorted({re.match(r'CMIP6_(.+?)_ssp',os.path.basename(f)).group(1) for f in glob.glob(A+'*ssp*')})
rows=[]
for reg in ['NCA','SCA']:
    all_={}
    for m in models:
        h=load(m,'historical')
        if h is None: continue
        for sc in SC:
            s=load(m,sc)
            if s is None or reg not in s or reg not in h: continue
            base=pd.concat([h[h.date.dt.year<=2014][['date',reg]],s[s.date.dt.year>2014][['date',reg]]],ignore_index=True)
            base=base[(base.date.dt.year>=2005)&(base.date.dt.year<=2020)]
            b=base.groupby(base.date.dt.month)[reg].mean()
            for y,(a,z) in {2050:(2041,2060),2080:(2071,2090)}.items():
                ss=s[(s.date.dt.year>=a)&(s.date.dt.year<=z)]
                f=ss.groupby(ss.date.dt.month)[reg].mean()
                if len(f)==12: all_.setdefault((sc,y),{})[m]=(f-b).values
    for (sc,y),v in all_.items():
        arr=np.array(list(v.values()))
        rows.append(dict(region=reg,sc=sc,year=y,n=len(arr),ann_med=float(np.median(arr,0).mean()),ann_p17=float(np.percentile(arr.mean(1),17)),ann_p83=float(np.percentile(arr.mean(1),83)),
                         **{f'med{i+1}':float(x) for i,x in enumerate(np.median(arr,0))},**{f'p17_{i+1}':float(x) for i,x in enumerate(np.percentile(arr,17,axis=0))},**{f'p83_{i+1}':float(x) for i,x in enumerate(np.percentile(arr,83,axis=0))}))
C=pd.DataFrame(rows).sort_values(['region','sc','year']);C.to_csv(S+'/work/epw/cmip6_stats.csv',index=False)
D=pd.read_csv(S+'/work/epw/deltas.csv')
for reg,city in (('NCA','GDL'),('SCA','CUE')):
    for r in C[C.region==reg].itertuples():
        dv=D[(D.city==city)&(D.sc==r.sc)&(D.year==r.year)].iloc[0];dmax=max(abs(getattr(r,f'med{i}')-dv[f'm{i}']) for i in range(1,13))
        assert dmax<1e-9,(reg,r.sc,r.year,dmax)
print(len(models),'model names;',C[['region','sc','year','n','ann_med','ann_p17','ann_p83']].round(2).to_string())
def stats(f,thr):
    L=[l.split(',') for l in open(f,errors='ignore').read().splitlines()[8:] if l.strip()];T=np.array([float(r[6]) for r in L])
    dmax=T.reshape(-1,24).max(1);dmin=T.reshape(-1,24).min(1);hot=dmax>=thr
    run=best=0
    for h in hot: run=run+1 if h else 0;best=max(best,run)
    return dict(meanT=T.mean(),p99=np.percentile(T,99),h30=int((T>30).sum()),h35=int((T>35).sum()),dtr=float((dmax-dmin).mean()),hot_days=int(hot.sum()),max_spell=int(best))
out=[]
for c in ['CDMX','GDL','CUE','HMO']:
    fb=f'{S}/work/epw/base/{c}.epw';L=[l.split(',') for l in open(fb,errors='ignore').read().splitlines()[8:] if l.strip()]
    thr=float(np.percentile(np.array([float(r[6]) for r in L]).reshape(-1,24).max(1),95))
    files=[('base','current',2022,fb)]+[('shift',sc,y,f'{S}/work/epw/future/{c}_{sc}_{y}.epw') for sc in SC for y in (2050,2080)]+[(k,sc,2080,f'{S}/work/epw/alt/{c}_{sc}_2080_{k}.epw') for sc in ('ssp245','ssp585') for k in ('stretch','uhi')]
    for k,sc,y,f in files: out.append(dict(city=c,file=k,sc=sc,year=y,hot_day_threshold=thr,**stats(f,thr)))
W=pd.DataFrame(out);W.to_csv(S+'/work/epw/weather_stats.csv',index=False)
print(W[(W.year!=2050)&W.sc.isin(['current','ssp245','ssp585'])].round(1).to_string())
