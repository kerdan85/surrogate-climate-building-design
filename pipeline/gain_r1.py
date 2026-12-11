"""R1: design gain against the space-filling sample only (Sobol designs, idx<128), which is what is available without any
surrogate, and a dominance check of each verified selection against all compliant simulated samples."""
import sys;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,econ,warnings;warnings.filterwarnings("ignore")
L=195.;d=pd.read_csv('work/doe.csv');x=pd.read_csv('work/cross_econ.csv');rows=[]
for hv,m in (('chiller','mech'),('gshp','mech'),('nv','nv')):
    q=d[d['mode']==m].copy();q['hvac']=hv
    if m=='nv':q['cool_load']=0.;q['E_ch']=0.;q['E_gs']=0.;q['E_fan']=0.
    rows.append(q)
s=pd.concat(rows,ignore_index=True);s['E']=[econ.elec(econ.plant_el(h,a,g,f),l,e) for h,a,g,f,l,e in zip(s.hvac,s.E_ch,s.E_gs,s.E_fan,s.light,s.equip)]
s['lcc']=[econ.lcc(econ.capex(a,b,c,h,p),E,h) for a,b,c,h,p,E in zip(s.wwr,s.wall,s.glazing,s.hvac,s.lpd,s.E)];s['co2']=econ.lcca(np.array([econ.embodied(a,b,c) for a,b,c in zip(s.wwr,s.wall,s.glazing)]),s.E.values);s['clim']=s.sc+'_'+s.year.astype(str)
R=[]
for (c,k),g in s.groupby(['city','clim']):
    own=x[(x.city==c)&(x.design==k)&(x.clim==k)].iloc[0];r=dict(city=c,clim=k,s_lcc=own.lcc,s_co2=own.co2)
    for lab,f in (('sobol',g[(g.discomfort<=L)&(g.idx<128)]),('all',g[g.discomfort<=L])):
        n=f[['lcc','co2']];n=(n-n.min())/(n.max()-n.min()+1e-9);b=f.loc[np.sqrt((n**2).sum(axis=1)).idxmin()]
        r[f'{lab}_n']=len(f);r[f'{lab}_dl']=(own.lcc/b.lcc-1)*100;r[f'{lab}_dc']=(own.co2/b.co2-1)*100
        r[f'{lab}_dominated']=int(((f.lcc<=own.lcc)&(f.co2<=own.co2)).sum());r[f'{lab}_dominates']=int(((f.lcc>=own.lcc)&(f.co2>=own.co2)).sum())
        r[f'{lab}_minl']=(own.lcc/f.lcc.min()-1)*100;r[f'{lab}_minc']=(own.co2/f.co2.min()-1)*100
    R.append(r)
R=pd.DataFrame(R);R.to_csv('work/gain_r1.csv',index=False)
for lab in ('sobol','all'):
    print(lab,R[[f'{lab}_n',f'{lab}_dl',f'{lab}_dc',f'{lab}_minl',f'{lab}_minc']].describe().round(1).loc[['mean','50%','min','max']].to_string())
    print(' selections dominated by any sample:',(R[f'{lab}_dominated']>0).sum(),'/36; mean share of samples it dominates',round((R[f'{lab}_dominates']/R[f'{lab}_n']).mean()*100,1),'%')
    print(R.groupby('city')[[f'{lab}_dl',f'{lab}_dc']].mean().round(1).to_string())
