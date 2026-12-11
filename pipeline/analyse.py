import sys,json,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import econ
from optimise import decode,pred,objectives,KL,EQ,LIMIT
pd.set_option('display.width',220,'display.max_columns',30,'display.max_rows',200)
x=pd.read_csv('work/cross.csv');x['clim']=x.sc+'_'+x.year.astype(str)
x['E']=[econ.elec(econ.plant_el(h,a,g,f),l,e) for h,a,g,f,l,e in zip(x.hvac,x.E_ch,x.E_gs,x.E_fan,x.light,x.equip)]
x['cx']=[econ.capex(a,b,c,h,l) for a,b,c,h,l in zip(x.wwr,x.wall,x.glazing,x.hvac,x.lpd)]
x['emb']=[econ.embodied(a,b,c) for a,b,c in zip(x.wwr,x.wall,x.glazing)]
x['lcc']=[econ.lcc(c,E,h) for c,E,h in zip(x.cx,x.E,x.hvac)];x['co2']=econ.lcca(x.emb,x.E)
x.to_csv('work/cross_econ.csv',index=False)
o=json.load(open('work/opt_verified.json'))
# surrogate-vs-EnergyPlus at the optima (own climate)
rows=[]
for c,v in o.items():
    D=decode(np.array(v['selected']+[v['robust']]));labs=v['clims']+['robust']
    for i,l in enumerate(labs):
        for cl in v['clims']:
            sc,y=cl.split('_');y=int(y);_,dis,li=pred(D.iloc[[i]],(c,sc,y));cool=pred.cool
            t=x[(x.city==c)&(x.design==l)&(x.clim==cl)].iloc[0]
            rows.append(dict(city=c,design=l,clim=cl,hvac=t.hvac,cool_p=cool[0],cool_t=t.cool_load,dis_p=dis[0],dis_t=t.discomfort,light_p=li[0],light_t=t.light))
v=pd.DataFrame(rows);v.to_csv('work/val_optima.csv',index=False)
m=v[v.hvac!='nv']
print('optima validation n',len(v),'mech',len(m),'cool CVRMSE',np.sqrt(((m.cool_p-m.cool_t)**2).mean())/m.cool_t.mean()*100,'bias',(m.cool_p-m.cool_t).mean()/m.cool_t.mean()*100,'max APE',(abs(m.cool_p-m.cool_t)/m.cool_t).max()*100)
print('discomfort MAE',abs(v.dis_p-v.dis_t).mean(),'class acc',((v.dis_p<=LIMIT)==(v.dis_t<=LIMIT)).mean())
print(v.groupby(['city','hvac']).apply(lambda g:pd.Series(dict(n=len(g),mae_d=abs(g.dis_p-g.dis_t).mean(),over=(g.dis_t>LIMIT).mean()))).round(2))
for c in o:
    print('=====',c);d=x[x.city==c]
    des=d.groupby('design').first()[['wwr','setpoint','lpd','ach','orient','wall','glazing','hvac']].round(1);print(des)
    print('LCC MUSD');print((d.pivot(index='design',columns='clim',values='lcc')/1e6).round(2).to_string())
    print('CO2 kt');print((d.pivot(index='design',columns='clim',values='co2')/1e6).round(2).to_string())
    print('E MWh');print((d.pivot(index='design',columns='clim',values='E')/1e3).round(0).to_string())
    print('disc');print(d.pivot(index='design',columns='clim',values='discomfort').round(0).to_string())
