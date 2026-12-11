"""Large surrogate-only screening: Saltelli sample per climate, used for variance-based sensitivity indices and to test
whether NSGA-II missed better designs. Results are surrogate predictions and are not EnergyPlus-verified."""
import sys,json,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from SALib.sample import sobol as ss
from SALib.analyze import sobol as sa
from optimise import decode,pred,objectives,LO,HI,LIMIT,S
NAMES=['wwr','setpoint','lpd','orient','ach','wall','glazing','hvac']
PB=dict(num_vars=8,names=NAMES,bounds=[[float(a),float(b)] for a,b in zip(LO,HI)])
Xs=ss.sample(PB,1024,calc_second_order=False,seed=1)  # 1024*(8+2)=10,240 designs
Opt=json.load(open(S+'/work/opt.json'))['res'];rows=[];sens=[]
for city in Opt:
    for k in Opt[city]['clims']:
        sc,y=k.rsplit('_',1);d=decode(Xs);c,dis,li=pred(d,(city,sc,int(y)));E,lc,ca=objectives(d,c,li)
        F=Opt[city]['pareto'][k]['F'];F=np.array(F);fe=F[:,2]<=LIMIT;ok=dis<=LIMIT
        rows.append(dict(city=city,sc=sc,year=int(y),n=len(d),feasible_share=float(ok.mean()),screen_min_lcc=float(lc[ok].min()/1e6) if ok.any() else None,nsga_min_lcc=float(F[fe,0].min()) if fe.any() else None,screen_min_carbon=float(ca[ok].min()/1e6) if ok.any() else None,nsga_min_carbon=float(F[fe,1].min()) if fe.any() else None))
        if (sc,int(y)) in [('current',2022),('ssp585',2080)]:
            for n,v in (('lcc',lc),('carbon',ca),('discomfort',dis)):
                r=sa.analyze(PB,v,calc_second_order=False,seed=1)
                sens+= [dict(city=city,sc=sc,year=int(y),obj=n,var=NAMES[i],S1=float(r['S1'][i]),ST=float(r['ST'][i])) for i in range(8)]
    print(city,flush=True)
pd.DataFrame(rows).to_csv(S+'/work/screen.csv',index=False);pd.DataFrame(sens).to_csv(S+'/work/sobol_indices.csv',index=False)
print(pd.DataFrame(rows).round(3).to_string())
