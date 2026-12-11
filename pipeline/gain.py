"""Design gain from surrogate-assisted search: verified selections vs as-built and vs the best compliant design among the 100 simulated samples per case."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,econ,warnings;warnings.filterwarnings("ignore")
L=195.;d=pd.read_csv('work/doe.csv');x=pd.read_csv('work/cross_econ.csv')
rows=[]
for hv,m in (('chiller','mech'),('gshp','mech'),('nv','nv')):
    q=d[d['mode']==m].copy();q['hvac']=hv
    if m=='nv':q['cool_load']=0.;q['E_ch']=0.;q['E_gs']=0.;q['E_fan']=0.
    rows.append(q)
s=pd.concat(rows,ignore_index=True);s['E']=[econ.elec(econ.plant_el(h,a,g,f),l,e) for h,a,g,f,l,e in zip(s.hvac,s.E_ch,s.E_gs,s.E_fan,s.light,s.equip)]
s['lcc']=[econ.lcc(econ.capex(a,b,c,h,p),E,h) for a,b,c,h,p,E in zip(s.wwr,s.wall,s.glazing,s.hvac,s.lpd,s.E)];s['co2']=econ.lcca(np.array([econ.embodied(a,b,c) for a,b,c in zip(s.wwr,s.wall,s.glazing)]),s.E.values);s['clim']=s.sc+'_'+s.year.astype(str)
R=[]
for (c,k),g in s.groupby(['city','clim']):
    f=g[g.discomfort<=L];own=x[(x.city==c)&(x.design==k)&(x.clim==k)].iloc[0];ab=x[(x.city==c)&(x.design=='asbuilt')&(x.clim==k)].iloc[0]
    n=f[['lcc','co2']];n=(n-n.min())/(n.max()-n.min()+1e-9);b=f.loc[np.sqrt((n**2).sum(axis=1)).idxmin()]
    R.append(dict(city=c,clim=k,n_ok=len(f),n=len(g),share_ok=len(f)/len(g),s_lcc=own.lcc/1e6,s_co2=own.co2/1e6,s_E=own.E/1e3,s_dis=own.discomfort,s_hv=own.hvac,b_lcc=b.lcc/1e6,b_co2=b.co2/1e6,b_E=b.E/1e3,b_dis=b.discomfort,b_hv=b.hvac,minl=f.lcc.min()/1e6,minc=f.co2.min()/1e6,a_lcc=ab.lcc/1e6,a_co2=ab.co2/1e6,a_E=ab.E/1e3))
R=pd.DataFrame(R);R.to_csv('work/gain.csv',index=False);pd.set_option('display.width',200)
R['dl']=(R.s_lcc/R.b_lcc-1)*100;R['dc']=(R.s_co2/R.b_co2-1)*100;R['al']=(R.s_lcc/R.a_lcc-1)*100;R['ac']=(R.s_co2/R.a_co2-1)*100;R['aE']=(R.s_E/R.a_E-1)*100
print(R.groupby('city')[['share_ok','dl','dc','al','ac','aE']].mean().round(1));print(R[['dl','dc','al','ac','aE']].describe().round(1));print('both better',((R.dl<0)&(R.dc<0)).sum(),'lcc',(R.dl<0).sum(),'co2',(R.dc<0).sum(),'worse both',((R.dl>0)&(R.dc>0)).sum())
print(R[R.clim=='ssp585_2080'][['city','n_ok','s_hv','b_hv','s_lcc','b_lcc','s_co2','b_co2','a_lcc','a_co2','s_dis','b_dis']].round(2).to_string());print(R[R.city=='HMO'][['clim','n_ok','s_hv','b_hv','s_lcc','b_lcc','s_co2','b_co2','s_dis']].round(2).to_string())
print((R.s_co2<R.minc).sum(),(R.s_lcc<R.minl).sum())
