"""R2 (reviewer 2, comment 6): one-at-a-time test in which HVAC electricity (plant and fans) is 10% higher throughout
the life, as a simple allowance for plant ageing, for the as-built, base-climate optimum and robust designs under
SSP5-8.5 2080 (same loads and economics as the sensitivity table of results.py). Writes work/sens_r2.json."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,econ
x=pd.read_csv('work/cross_econ.csv');out={}
for c in ['CDMX','GDL','CUE','HMO']:
    g=x[(x.city==c)&(x.clim=='ssp585_2080')&(x.design.isin(['asbuilt','current_2022','robust']))].set_index('design').loc[['asbuilt','current_2022','robust']]
    pl=np.array([econ.plant_el(h,a,b,f) for h,a,b,f in zip(g.hvac,g.E_ch,g.E_gs,g.E_fan)])
    E0=g.E.values;E1=E0+0.10*pl;o={}
    for k,E in (('base',E0),('hvac10',E1)):
        l=np.array([econ.lcc(cx,e,h) for cx,e,h in zip(g.cx,E,g.hvac)]);ca=econ.lcca(g.emb.values,E)
        o[k]={d:dict(lcc=float(l[i]/1e6),co2=float(ca[i]/1e6)) for i,d in enumerate(g.index)}
    o['d_lcc_pct']={d:(o['hvac10'][d]['lcc']/o['base'][d]['lcc']-1)*100 for d in g.index};o['d_co2_pct']={d:(o['hvac10'][d]['co2']/o['base'][d]['co2']-1)*100 for d in g.index}
    out[c]=o;print(c,{d:(round(o['hvac10'][d]['lcc'],2),round(o['hvac10'][d]['co2'],2)) for d in g.index},{d:(round(o['d_lcc_pct'][d],2),round(o['d_co2_pct'][d],2)) for d in g.index})
json.dump(out,open('work/sens_r2.json','w'),indent=1)
