"""R1 post-processing sensitivities on the cross-climate EnergyPlus results (no new simulations).
Plant (comment 2): constant-COP versus curve-based plant energy; GSHP drift 0/3/6 K; GSHP versus chiller for the same design.
Comfort (comment 7): mechanically conditioned designs judged with the adaptive band instead of EN 16798-1; limit 117/195/390 h."""
import sys,json;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,econ
x=pd.read_csv('work/cross_econ.csv');out={}
m=x[x.hvac!='nv'].copy()
m['scop_ch']=m.cool_load/(m.E_ch-0.044*m.cool_load-m.heat_load/3.0)
out['scop_chiller']=dict(median=float(m.scop_ch.median()),p10=float(m.scop_ch.quantile(.1)),p90=float(m.scop_ch.quantile(.9)))
m['E_const']=m.cool_load/econ.COP_OLD['chiller']*1.15 if hasattr(econ,'COP_OLD') else m.cool_load/4.5*1.15
out['plant_vs_const']=dict(ratio_median=float(((m.E_ch+m.E_fan)/m.E_const).median()),fan_share=float((m.E_fan/(m.E_ch+m.E_fan)).median()))
def lcc_co2(r,pl):
    E=r.light+r.equip+pl;return econ.lcc(r.cx,E,r.hvac)/1e6,econ.lcca(r.emb,E)/1e6
rows=[]
for _,r in x[x.hvac=='gshp'].iterrows():
    for D,col in ((0,'E_gs0'),(3,'E_gs'),(6,'E_gs6')):
        l,c=lcc_co2(r,r[col]+r.E_fan);rows.append(dict(city=r.city,design=r.design,clim=r.clim,drift=D,lcc=l,co2=c))
    cx=r.cx+(econ.C_HVAC['chiller']-econ.C_HVAC['gshp'])*econ.COND;E=r.light+r.equip+r.E_ch+r.E_fan
    rows.append(dict(city=r.city,design=r.design,clim=r.clim,drift='chiller',lcc=econ.lcc(cx,E,'chiller')/1e6,co2=econ.lcca(econ.embodied(r.wwr,r.wall,r.glazing),E)/1e6))
G=pd.DataFrame(rows);G.to_csv('work/sens_gshp.csv',index=False)
if len(G):
    p=G.pivot_table(index=['city','design','clim'],columns='drift',values=['lcc','co2'])
    out['gshp']=dict(n=len(p),lcc_drift6_vs0=float((p['lcc'][6]/p['lcc'][0]-1).mean()*100),co2_drift6_vs0=float((p['co2'][6]/p['co2'][0]-1).mean()*100),
        gshp_beats_chiller_lcc_d6=float((p['lcc'][6]<p['lcc']['chiller']).mean()),gshp_beats_chiller_co2_d6=float((p['co2'][6]<p['co2']['chiller']).mean()))
CL=sorted(x.clim.unique());off=x[x.design.isin(CL)&(x.design!=x.clim)]
out['limit']={str(L):int((off.discomfort>L).sum()) for L in (117,195,390)}
mm=off[off.hvac!='nv'];out['mech_comfort']=dict(n=len(mm),breach_en=int((mm.discomfort>195).sum()),breach_adaptive=int((mm.disc_adapt>195).sum()))
nv=x[x.hvac=='nv'];out['nv_hot_share']=float((nv.disc_hot/nv.discomfort.clip(lower=1)).median())
json.dump(out,open('work/sens_post.json','w'),indent=1);print(json.dumps(out,indent=1))
