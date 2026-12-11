"""R1, reviewer comment 9: joint uncertainty in economic and carbon parameters over the 50-year life, with operational
electricity following each SSP pathway through time (linear between the base climate in 2026, 2050 and 2080).
Latin hypercube over: discount rate, tariff, real tariff escalation, grid factor in 2050 (linear decline from 0.45 in
2026), embodied-carbon multiplier, HVAC capital-cost multiplier, GSHP ground-temperature drift. Applied to the
EnergyPlus results of the as-built, the nine selected and the robust design in each city."""
import sys;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,econ
from scipy.stats import qmc
x=pd.read_csv('work/cross_econ.csv');N=2000
B=dict(r=(0.03,0.08),tar=(0.09,0.15),esc=(-0.01,0.03),ef50=(0.10,0.45),emb=(0.8,1.2),hv=(0.8,1.2),drift=(0.0,6.0))
K=list(B);U=qmc.scale(qmc.LatinHypercube(len(K),seed=1).random(N),[B[k][0] for k in K],[B[k][1] for k in K]);Pm=pd.DataFrame(U,columns=K)
yrs=np.arange(50);cal=2026+yrs
def Etraj(E0,E50,E80): return np.interp(cal,[2026,2050,2080],[E0,E50,E80])
def egs(r,D): return np.interp(D,[0,3,6],[r.E_gs0,r.E_gs,r.E_gs6])
rows=[]
for c,g in x.groupby('city'):
    for sc in ['ssp126','ssp245','ssp370','ssp585']:
        for d,h in g.groupby('design'):
            h=h.set_index('clim');base,m50,m80=h.loc['current_2022'],h.loc[f'{sc}_2050'],h.loc[f'{sc}_2080'];hv=base.hvac
            def E(rw,D):
                pl=0 if hv=='nv' else (rw.E_ch if hv=='chiller' else egs(rw,D))+rw.E_fan
                return rw.light+rw.equip+pl
            for i,p in Pm.iterrows():
                Et=Etraj(E(base,p.drift),E(m50,p.drift),E(m80,p.drift))
                h0=econ.C_HVAC[hv]*econ.COND*p.hv;cx=base.cx+h0-econ.C_HVAC[hv]*econ.COND
                disc=(1+p.r)**-(yrs+1);tar=p.tar*(1+p.esc)**yrs
                lcc=cx+np.sum((Et*tar+econ.OM[hv]*h0)*disc)+h0*(1+p.r)**-25
                ef=np.interp(cal,[2026,2050,2080],[0.45,p.ef50,p.ef50])
                co2=base.emb*p.emb+np.sum(Et*ef)
                rows.append((c,sc,d,i,lcc/1e6,co2/1e6))
    print(c,flush=True)
M=pd.DataFrame(rows,columns=['city','sc','design','i','lcc','co2']);M.to_csv('work/mc.csv',index=False)
# summaries: spread, share of samples in which each design is non-dominated, rank of the robust design
S=[]
for (c,sc,i),g in M.groupby(['city','sc','i']):
    L=g.lcc.values;C=g.co2.values;nd=[not np.any((L<=L[j])&(C<=C[j])&((L<L[j])|(C<C[j]))) for j in range(len(g))]
    for j,d in enumerate(g.design.values): S.append((c,sc,d,i,nd[j],L[j]/L[list(g.design).index('asbuilt')]-1,C[j]/C[list(g.design).index('asbuilt')]-1))
S=pd.DataFrame(S,columns=['city','sc','design','i','nondom','dlcc','dco2']);S.to_csv('work/mc_summary.csv',index=False)
print(S.groupby(['city','design']).agg(nondom=('nondom','mean'),dlcc_p5=('dlcc',lambda v:np.percentile(v,5)),dlcc_p95=('dlcc',lambda v:np.percentile(v,95)),dco2_p5=('dco2',lambda v:np.percentile(v,5)),dco2_p95=('dco2',lambda v:np.percentile(v,95))).round(3).to_string())
