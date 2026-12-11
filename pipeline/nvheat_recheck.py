"""R2 (reviewer 4, comment 2): zone-level comfort of the naturally ventilated Mexico City designs, without and with heating.
The naturally ventilated designs have no heating, and the zone-level results of sat_recheck.py show that the two small
ground-floor zones are often cold. This script re-simulates those designs (and the base variant for comparison) with an
ideal-loads heating system that holds 20 C operative temperature in occupied hours (the same heating schedule as the
mechanical designs), natural ventilation unchanged and no cooling: a simple mixed-mode variant. It reports, per zone, the
occupied hours outside the adaptive band split into cold-side and hot-side hours, the same with the cold side judged
against the 20 C heating setpoint (mixed-mode criterion, columns *_mm and coldmm_*), and the heating demand.
Writes work/nvheat_recheck.csv."""
import sys,os,csv,time,shutil,subprocess,tempfile;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,model,plant
from doe import CAL,S
from crosstest import ep,CLS
import sat_recheck as SR
OUT=S+'/work/nvheat_recheck.csv';ZN=SR.ZN;A=SR.A
def idf_heat(p,Tg):
    s=model.idf(p,Tg);add=["Schedule:Compact,CtlH,Any,Through: 12/31,For: AllDays,Until: 24:00,1;","ThermostatSetpoint:SingleHeating,SH,Htg;"]
    for n,poly,z0,z1,Ar in model.ZONES:
        add.append(f"""ZoneControl:Thermostat,{n}_T,{n},CtlH,ThermostatSetpoint:SingleHeating,SH;
ZoneControl:Thermostat:OperativeTemperature,{n}_T,Constant,0.5;
ZoneHVAC:EquipmentConnections,{n},{n}_EL,{n}_In,,{n}_Node,{n}_Ret;
ZoneHVAC:EquipmentList,{n}_EL,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,{n}_IL,1,1,,;
NodeList,{n}_In,{n}_Sup;
ZoneHVAC:IdealLoadsAirSystem,{n}_IL,,{n}_Sup,,,50,13,0.015,0.008,NoLimit,,,NoLimit,,,,,ConstantSensibleHeatRatio,0.75,None,,,None,NoEconomizer,None,0,0;""")
    return s+'\n'.join(add)+'\n'
def zmet(d,p):
    import csv as _c
    rows=list(_c.reader(open(d+'/eplusout.csv')));h=rows[0]
    T_i=[i for i,c in enumerate(h) if 'Operative Temperature' in c and 'TECHO' not in c.upper()];to=[i for i,c in enumerate(h) if 'Outdoor Air Drybulb' in c][0]
    heat=[i for i,c in enumerate(h) if 'Ideal Loads Zone Total Heating' in c];fl=[i for i,c in enumerate(h) if 'Supply Air Standard Density Volume Flow' in c]
    hourly=[r for r in rows[1:] if r[to]!='' and r[T_i[0]]!='']
    H=np.array([[float(r[i]) for i in T_i] for r in hourly]);To=np.array([float(r[to]) for r in hourly])
    Qh=np.array([[float(r[i]) if r[i] else 0 for i in heat] for r in hourly]).sum(1)/3600.0 if heat else np.zeros(len(To))
    F=np.array([[float(r[i]) if r[i] else 0 for i in fl] for r in hourly]).sum(1) if fl else np.zeros(len(To))
    Tm=np.convolve(np.r_[To[-720:],To],np.ones(720)/720,'valid')[1:];Tm=np.clip(Tm[:len(To)],10,33.5)
    lo=(0.31*Tm+17.8-3.5)[:,None];hi=(0.31*Tm+17.8+3.5)[:,None]
    hr=np.arange(len(To))%24;day=(np.arange(len(To))//24)%7;wd=(hr>=7)&(hr<22)&(day>=1)&(day<=5)
    cold=(H<lo)[wd].sum(0);hot=(H>hi)[wd].sum(0);aw=lambda v:float((v*A).sum()/A.sum())
    exc=np.clip(H-hi,0,None)+np.clip(lo-H,0,None);sp=SR.spells((H<lo)|(H>hi),wd)
    # mixed-mode criterion for the heated variant: cold side against the 20 C heating setpoint (EN 16798-1 Category II lower
    # limit, with the study's 0.1 K tolerance), warm side against the adaptive upper limit (no mechanical cooling)
    lm=20.0-model.TOL;cm=(H<lm)[wd].sum(0);em=np.clip(H-hi,0,None)+np.clip(lm-H,0,None);sm=SR.spells((H<lm)|(H>hi),wd)
    mm=dict(hrs_mm=aw(cm+hot),hrs_cold_mm=aw(cm),worst_zone_mm=float((cm+hot).max()),worst_zone_mm_name=ZN[int((cm+hot).argmax())],dh_mm=aw(em[wd].sum(0)),
            spell_mm_max=float(sm.max()),**{f'coldmm_{z}':float(v) for z,v in zip(ZN,cm)})
    return dict(hrs=aw(cold+hot),hrs_cold=aw(cold),hrs_hot=aw(hot),worst_zone=float((cold+hot).max()),worst_zone_name=ZN[int((cold+hot).argmax())],
                dh=aw(exc[wd].sum(0)),spell_max=float(sp.max()),spell_aw=aw(sp),**mm,
                **{f'cold_{z}':float(v) for z,v in zip(ZN,cold)},**{f'hot_{z}':float(v) for z,v in zip(ZN,hot)},
                heat_MWh=float(Qh.sum()/1e6),heat_el_MWh=float((Qh/plant.COPH_CH).sum()/1e6+plant.SFP*F.sum()/1e6))
def job(a):
    c,lab,d,sc,y,var=a
    p=dict(model.BASE,**CAL);p.update(d);epw=ep(c,sc,y);dd=tempfile.mkdtemp(dir=S+'/runs')
    open(dd+'/in.idf','w').write(idf_heat(p,model.ground(epw)) if var=='heat' else model.idf(p,model.ground(epw)))
    r=subprocess.run([model.EP,'-w',epw,'-d',dd,'-r',dd+'/in.idf'],capture_output=True,text=True)
    err=open(dd+'/eplusout.err').read() if os.path.exists(dd+'/eplusout.err') else r.stdout[-2000:]
    if r.returncode!=0 or 'Fatal  **' in err:
        shutil.rmtree(dd);return dict(city=c,design=lab,sc=sc,year=y,variant=var,error=' | '.join(l for l in err.splitlines() if 'Severe' in l or 'Fatal' in l)[:500])
    m=zmet(dd,p);shutil.rmtree(dd);return dict(city=c,design=lab,sc=sc,year=y,variant=var,**m)
if __name__=='__main__':
    D=SR.designs();D=D[(D.city=='CDMX')&(D.hvac=='nv')]
    J=[('CDMX',r.design,{k:getattr(r,k) for k in ('wwr','setpoint','wall','lpd','orient','ach','glazing','hvac')},sc,y,var) for var in ('noheat','heat') for r in D.itertuples() for sc,y in CLS]
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    print(len(D),'designs;',len(J),'runs',flush=True);R=[]
    with mp.Pool(2) as P:
        for r in P.imap_unordered(job,J,chunksize=1):
            if 'error' in r: print('ERROR',r,flush=True);continue
            R.append(r)
    pd.DataFrame(R).to_csv(OUT,index=False);print('DONE',flush=True)
