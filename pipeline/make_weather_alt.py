"""Alternative future weather (reviewer comment 3): applied to SSP2-4.5 and SSP5-8.5, 2080, for all cities.
stretch: monthly change amplified on the hot tail, dT_h = dT_m (1 + a z_h), z = standardised hourly anomaly within the month
         (clipped to +/-2.5), a = 0.25, so the monthly mean change is preserved and the 99th percentile warms ~1.6 x the mean.
uhi:     shift morph plus an urban increment of +1.5 K at night (20:00-06:00) and +0.5 K by day.
Dew point is recomputed with relative humidity held constant, as in the main files."""
import os,numpy as np,pandas as pd
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=pd.read_csv(S+'/work/epw/deltas.csv');os.makedirs(S+'/work/epw/alt',exist_ok=True)
def tdp(T,RH):
    a,b=17.625,243.04;g=np.log(np.clip(RH,1,100)/100)+a*T/(b+T);return b*g/(a-g)
for _,r in D.iterrows():
    if r.year!=2080 or r.sc not in('ssp245','ssp585'): continue
    L=open(f'{S}/work/epw/base/{r.city}.epw',errors='ignore').read().splitlines();head,body=L[:8],[l.split(',') for l in L[8:] if l.strip()]
    T0=np.array([float(b[6]) for b in body]);mo=np.array([int(b[1]) for b in body]);hr=np.array([int(b[3]) for b in body]);RH=np.array([float(b[8]) for b in body])
    dm=np.array([r[f'm{m}'] for m in mo]);z=np.zeros_like(T0)
    for m in range(1,13):
        k=mo==m;z[k]=np.clip((T0[k]-T0[k].mean())/T0[k].std(),-2.5,2.5)
    V={'stretch':T0+dm*(1+0.25*z),'uhi':T0+dm+np.where((hr>=20)|(hr<=6),1.5,0.5)}
    for k,T in V.items():
        B=[list(b) for b in body]
        for b,t,h in zip(B,T,RH): b[6]='%.1f'%t;b[7]='%.1f'%tdp(t,h)
        hh=list(head);hh[5]=f'COMMENTS 1,Alternative morph ({k}) {r.city} {r.sc} {int(r.year)}'
        open(f'{S}/work/epw/alt/{r.city}_{r.sc}_2080_{k}.epw','w').write('\n'.join(hh+[','.join(b) for b in B])+'\n')
        m=pd.read_csv(f'{S}/work/epw/future/{r.city}_{r.sc}_2080.epw',skiprows=8,header=None)[6].values
        print(r.city,r.sc,k,'mean %.2f vs %.2f | p99 %.1f vs %.1f | h>30 %d vs %d'%(T.mean(),m.mean(),np.percentile(T,99),np.percentile(m,99),(T>30).sum(),(m>30).sum()))
