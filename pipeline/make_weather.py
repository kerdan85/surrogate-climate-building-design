"""Future EPWs: monthly delta-shift morphing with RH held constant.
CDMX: monthly deltas from Barceinas Xicotencatl (2024), Tables 25-26 (Future Weather Generator). Other cities: CMIP6 multi-model median, IPCC WGI Atlas regional land means."""
import glob,re,json,os,numpy as np,pandas as pd,math
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A=S+'/atlas/datasets-aggregated-regionally/data/CMIP6/CMIP6_tas_land/'
SC=['ssp126','ssp245','ssp370','ssp585']
cur=[13.4,15.7,16.6,19.1,19.8,18.5,17.2,17.3,17.4,16.8,15.2,14.4]
T25={'ssp126':[14.4,16.8,18.3,20.8,21.8,20.5,18.7,18.8,18.5,17.6,16.8,15.3],'ssp245':[14.8,17.2,18.3,20.5,21.2,20.0,18.8,19.0,19.1,18.0,17.1,15.8],'ssp370':[14.6,16.7,18.7,20.9,21.3,20.0,18.7,19.0,18.9,18.0,16.5,15.9],'ssp585':[14.8,17.7,18.8,21.3,21.7,20.3,19.0,19.1,19.0,18.3,17.2,16.5]}
T26={'ssp126':[15.1,17.4,18.5,20.6,22.0,20.8,19.0,19.2,19.2,18.2,16.8,15.6],'ssp245':[15.7,17.8,19.7,21.5,22.2,21.0,19.8,19.8,19.8,18.9,17.4,16.9],'ssp370':[16.0,19.3,20.2,21.7,22.6,21.1,20.0,20.5,20.4,19.5,18.5,17.0],'ssp585':[17.5,19.5,20.9,22.7,23.2,22.1,21.0,21.0,21.0,20.1,18.7,18.2]}
def load(model,sc):
    f=f'{A}CMIP6_{model}_{sc}_r1i1p1f1.csv'
    if not os.path.exists(f): fs=glob.glob(f'{A}CMIP6_{model}_{sc}_*.csv'); f=fs[0] if fs else None
    if not f: return None
    d=pd.read_csv(f,comment='#'); d['date']=pd.to_datetime(d['date']);return d
models=sorted({re.match(r'CMIP6_(.+?)_ssp',os.path.basename(f)).group(1) for f in glob.glob(A+'*ssp*')})
res={}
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
    for k,v in all_.items():
        arr=np.array(list(v.values()));res[(reg,)+k]=dict(n=len(arr),med=np.median(arr,0),p17=np.percentile(arr,17,axis=0),p83=np.percentile(arr,83,axis=0))
print('models',len(models))
for k in sorted(res): print(k,'n',res[k]['n'],'annual med %.2f (%.2f-%.2f)'%(res[k]['med'].mean(),res[k]['p17'].mean(),res[k]['p83'].mean()))
D={}
for sc in SC:
    D[('CDMX',sc,2050)]=np.array(T25[sc])-np.array(cur);D[('CDMX',sc,2080)]=np.array(T26[sc])-np.array(cur)
    print('thesis CDMX',sc,'2050 %.2f 2080 %.2f | Atlas NCA %.2f %.2f'%(D[('CDMX',sc,2050)].mean(),D[('CDMX',sc,2080)].mean(),res[('NCA',sc,2050)]['med'].mean(),res[('NCA',sc,2080)]['med'].mean()))
    for y in (2050,2080):
        D[('HMO',sc,y)]=res[('NCA',sc,y)]['med'];D[('GDL',sc,y)]=res[('NCA',sc,y)]['med'];D[('CUE',sc,y)]=res[('SCA',sc,y)]['med']
def tdp(T,RH):
    a,b=17.625,243.04;g=np.log(np.clip(RH,1,100)/100)+a*T/(b+T);return b*g/(a-g)
os.makedirs(S+'/work/epw/future',exist_ok=True)
rows=[]
for (c,sc,y),dv in D.items():
    L=open(f'{S}/work/epw/base/{c}.epw',errors='ignore').read().splitlines()
    head,body=L[:8],[l.split(',') for l in L[8:] if l.strip()]
    for r in body:
        m=int(r[1]);T=float(r[6])+dv[m-1];RH=float(r[8]);r[6]='%.1f'%T;r[7]='%.1f'%tdp(np.array(T),np.array(RH))
    head[5]='COMMENTS 1,Monthly delta-shift morph (RH constant) %s %s %d; source %s'%(c,sc,y,'thesis FWG Tables 25-26' if c=='CDMX' else 'CMIP6 median IPCC Atlas regional land')
    open(f'{S}/work/epw/future/{c}_{sc}_{y}.epw','w').write('\n'.join(head+[','.join(r) for r in body])+'\n')
    T=np.array([float(r[6]) for r in body]);rows.append(dict(city=c,sc=sc,year=y,dT=float(dv.mean()),meanT=float(T.mean()),maxT=float(T.max()),**{f'm{i+1}':float(dv[i]) for i in range(12)}))
pd.DataFrame(rows).to_csv(S+'/work/epw/deltas.csv',index=False)
print(pd.DataFrame(rows)[['city','sc','year','dT','meanT','maxT']].round(2).to_string())
