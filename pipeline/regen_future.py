"""Rebuilds the future EPWs from the monthly deltas stored in work/epw/deltas.csv (same morph as make_weather.py,
without re-reading the IPCC Atlas): dry-bulb shifted by the monthly delta, dew point recomputed with RH held constant."""
import os,numpy as np,pandas as pd
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def tdp(T,RH):
    a,b=17.625,243.04;g=np.log(np.clip(RH,1,100)/100)+a*T/(b+T);return b*g/(a-g)
D=pd.read_csv(S+'/work/epw/deltas.csv');os.makedirs(S+'/work/epw/future',exist_ok=True)
for _,r in D.iterrows():
    c,sc,y=r.city,r.sc,int(r.year);dv=np.array([r[f'm{i}'] for i in range(1,13)])
    L=open(f'{S}/work/epw/base/{c}.epw',errors='ignore').read().splitlines()
    head,body=L[:8],[l.split(',') for l in L[8:] if l.strip()]
    for b in body:
        m=int(b[1]);T=float(b[6])+dv[m-1];RH=float(b[8]);b[6]='%.1f'%T;b[7]='%.1f'%tdp(np.array(T),np.array(RH))
    head[5]='COMMENTS 1,Monthly delta-shift morph (RH constant) %s %s %d; source %s'%(c,sc,y,'thesis FWG Tables 25-26' if c=='CDMX' else 'CMIP6 median IPCC Atlas regional land')
    open(f'{S}/work/epw/future/{c}_{sc}_{y}.epw','w').write('\n'.join(head+[','.join(b) for b in body])+'\n')
