"""Generates the EnergyPlus IDF of the library from geometry recovered from BibliotecaCCM_Calibrada.dsb and runs it."""
import json,os,subprocess,shutil,tempfile,math,glob,numpy as np,csv
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EP=glob.glob(S+'/ep/EnergyPlus*/energyplus')[0]
Z=json.load(open(S+'/zones.json'))
FOOT=[(-3.3,0.3),(47.7,0.3),(47.7,51.3),(-3.3,51.3)]
def pb(name):
    p=[z for z in Z if z['name']==name][0]['poly'];a=0.5*sum(p[i][0]*p[(i+1)%len(p)][1]-p[(i+1)%len(p)][0]*p[i][1] for i in range(len(p)))
    return [tuple(x) for x in (p if a>0 else p[::-1])]
# floor areas stored in the DesignBuilder model (m2), service zones merged per storey
ZONES=[('PB1',pb('PB1:Zona1'),0,5,351.94),('PB2',pb('PB2:Zona1'),0,5,431.56),('P1',FOOT,5,8.5,2495.17),('P2',FOOT,8.5,12,2110.90),('P3',FOOT,12,15.5,2515.39),('P4',FOOT,15.5,19,2125.76)]
TECHO=('Techo',FOOT,19,19.8,2530.26)
COND=sum(z[4] for z in ZONES)
BASE=dict(wwr=90,setpoint=23.0,wall='code',lpd=6.0,orient=0,ach=0.3,glazing='double',hvac='chiller',
          occ=0.03,epd=3.0,fin=0.55,oa=8.0,summer=0.75,winter=0.75,aux=0.15,lights_frac=0.75,sat=0.4)
WALL={'none':1.65,'code':0.70,'sota':0.25}
GLZ={'single':(5.70,0.81,0.88),'double':(1.65,0.40,0.70),'triple':(1.07,0.30,0.60)}
COP={'chiller':4.5,'gshp':5.8,'nv':None}
def v(pts): return ',\n'.join('  %.3f,%.3f,%.3f'%p for p in pts)
def surf(n,t,c,zn,bc,obc,sun,wind,pts): 
    return f"BuildingSurface:Detailed,{n},{t},{c},{zn},,{bc},{obc},{sun},{wind},autocalculate,{len(pts)},\n{v(pts)};\n"
def idf(p,Tg=None):
    ug,sh,vt=GLZ[p['glazing']];sh=sh*p['fin'] if p['fin'] else sh
    R=max(1/WALL[p['wall']]-0.17,0.01)
    o=[f"""Version,25.1;
SimulationControl,No,No,No,No,Yes,No,1;
Building,Biblioteca,{p['orient']},City,0.04,0.4,FullInteriorAndExterior,50,6;
Timestep,4;
RunPeriod,Y,1,1,,12,31,,Sunday,No,No,No,Yes,Yes;
GlobalGeometryRules,UpperLeftCorner,Counterclockwise,Relative,Relative,Relative;
ScheduleTypeLimits,Any,,,Continuous;
Material:NoMass,Rwall,MediumRough,{R:.3f},0.9,0.6,0.6;
Material,Conc,MediumRough,0.30,1.13,2300,900,0.9,0.6,0.6;
Material,Conc10,MediumRough,0.10,1.13,2300,900,0.9,0.6,0.6;
Material,Ins,MediumRough,0.05,0.035,30,1400,0.9,0.6,0.6;
Construction,CWall,Rwall;
Construction,CSlab,Conc;
Construction,CRoof,Ins,Conc;
Construction,CMass,Conc10;
WindowMaterial:SimpleGlazingSystem,Glz,{ug},{sh:.3f},{vt};
Construction,CWin,Glz;
"""]
    S0="Through: 7/1,For: Weekdays,Until: 7:00,{b},Until: 22:00,{f},Until: 24:00,{b},For: Saturday,Until: 8:00,{b},Until: 14:00,{s},Until: 24:00,{b},For: AllOtherDays,Until: 24:00,{b},"
    def sched(n,b):
        def seg(th,f): return f"Through: {th},For: Weekdays,Until: 7:00,{b},Until: 22:00,{f:.3f},Until: 24:00,{b},For: Saturday,Until: 8:00,{b},Until: 14:00,{f*p['sat']:.3f},Until: 24:00,{b},For: AllOtherDays,Until: 24:00,{b}"
        return f"Schedule:Compact,{n},Any,{seg('1/7',p['winter'])},{seg('6/30',1.0)},{seg('8/7',p['summer'])},{seg('12/20',p.get('autumn',1.0))},{seg('12/31',p['winter'])};\n"
    o+=[sched('Occ',0.0),sched('Lit',0.05),sched('Eqp',p.get('ebase',0.15))]
    o.append(f"Schedule:Compact,Act,Any,Through: 12/31,For: AllDays,Until: 24:00,120;\nSchedule:Compact,On,Any,Through: 12/31,For: AllDays,Until: 24:00,1;\nSchedule:Compact,Htg,Any,Through: 12/31,For: Weekdays,Until: 6:00,-50,Until: 22:00,{p.get('heat_sp',20.0):.1f},Until: 24:00,-50,For: Saturday,Until: 7:00,-50,Until: 14:00,{p.get('heat_sp',20.0):.1f},Until: 24:00,-50,For: AllOtherDays,Until: 24:00,-50;\n")
    o.append(f"Schedule:Compact,Clg,Any,Through: 12/31,For: Weekdays,Until: 7:00,28,Until: 22:00,{p['setpoint']:.2f},Until: 24:00,28,For: AllOtherDays,Until: 24:00,28;\nThermostatSetpoint:DualSetpoint,Dual,Htg,Clg;\nSchedule:Compact,CtlT,Any,Through: 12/31,For: AllDays,Until: 24:00,4;\n")
    o.append(f"DesignSpecification:OutdoorAir,OA,Flow/Person,{p['oa']/1000:.4f};\n")
    for n,poly,z0,z1,A in ZONES+[TECHO]:
        o.append(f"Zone,{n},0,0,0,0,1,1,{z1-z0},{A*(z1-z0):.1f},{A};\n")
        N=len(poly)
        for i in range(N):
            a,b=poly[i],poly[(i+1)%N];L=math.dist(a,b)
            pts=[(a[0],a[1],z1),(a[0],a[1],z0),(b[0],b[1],z0),(b[0],b[1],z1)]
            if n=='Techo': o.append(surf(f'{n}_W{i}','Wall','CRoof',n,'Outdoors','','SunExposed','WindExposed',pts));continue
            o.append(surf(f'{n}_W{i}','Wall','CWall',n,'Outdoors','','SunExposed','WindExposed',pts))
            H=z1-z0;w=p['wwr']/100
            if L>1:
                fw=0.98;hg=min(w*H/fw,0.96*H);ww=L*w*H/hg/L*L if False else L*min(fw,w*H/hg)
                dx,dy=(b[0]-a[0])/L,(b[1]-a[1])/L;off=(L-ww)/2;zs=z0+(H-hg)/2
                A1=(a[0]+dx*off,a[1]+dy*off);A2=(a[0]+dx*(off+ww),a[1]+dy*(off+ww))
                pw=[(A1[0],A1[1],zs+hg),(A1[0],A1[1],zs),(A2[0],A2[1],zs),(A2[0],A2[1],zs+hg)]
                o.append(f"FenestrationSurface:Detailed,{n}_G{i},Window,CWin,{n}_W{i},,autocalculate,,1,4,\n{v(pw)};\n")
        fl=[(x,y,z0) for x,y in poly[::-1]];cl=[(x,y,z1) for x,y in poly]
        if n in('PB1','PB2'):
            o.append(surf(f'{n}_F','Floor','CSlab',n,'Ground','','NoSun','NoWind',fl));o.append(surf(f'{n}_C','Ceiling','CSlab',n,'Adiabatic','','NoSun','NoWind',cl))
        elif n=='P1':
            o.append(surf(f'{n}_F','Floor','CSlab',n,'Outdoors','','NoSun','WindExposed',fl));o.append(surf(f'{n}_C','Ceiling','CSlab',n,'Surface','P2_F','NoSun','NoWind',cl))
        elif n in('P2','P3','P4'):
            lo={'P2':'P1','P3':'P2','P4':'P3'}[n];up={'P2':'P3','P3':'P4','P4':'Techo'}[n]
            o.append(surf(f'{n}_F','Floor','CSlab',n,'Surface',f'{lo}_C','NoSun','NoWind',fl));o.append(surf(f'{n}_C','Ceiling','CSlab',n,'Surface',f'{up}_F','NoSun','NoWind',cl))
        else:
            o.append(surf(f'{n}_F','Floor','CSlab',n,'Surface','P4_C','NoSun','NoWind',fl));o.append(surf(f'{n}_R','Roof','CRoof',n,'Outdoors','','SunExposed','WindExposed',cl))
        o.append(f"ZoneInfiltration:DesignFlowRate,{n}_I,{n},On,AirChanges/Hour,,,,{p['ach']},1,0,0,0;\n")
        if n=='Techo':continue
        cx=sum(q[0] for q in poly)/len(poly);cy=sum(q[1] for q in poly)/len(poly);zr=z0+0.8
        if n in('PB1','PB2'):
            refs=[(cx,cy,zr,0.5)]
        else:
            refs=[(cx,0.3+6,zr,0.1),(cx,51.3-6,zr,0.1),(-3.3+6,cy,zr,0.1),(47.7-6,cy,zr,0.1)]
        for j,rf in enumerate(refs): o.append(f"Daylighting:ReferencePoint,{n}_R{j},{n},{rf[0]:.2f},{rf[1]:.2f},{rf[2]:.2f};\n")
        o.append(f"Daylighting:Controls,{n}_DL,{n},SplitFlux,On,Continuous,0.3,0.2,,1.0,{n}_R0,0,,,"+",".join(f"{n}_R{j},{rf[3]},300" for j,rf in enumerate(refs))+";\n")
        o.append(f"InternalMass,{n}_M,CMass,{n},,{A:.1f};\n")
        o.append(f"People,{n}_P,{n},Occ,People/Area,,{p['occ']},,0.3,,Act;\n")
        o.append(f"Lights,{n}_L,{n},Lit,Watts/Area,,{p['lpd']},,0,0.42,0.18,1,General;\n")
        o.append(f"ElectricEquipment,{n}_E,{n},Eqp,Watts/Area,,{p['epd']},,0,0.3,0;\n")
        if p['hvac']=='nv':
            o.append(f"ZoneVentilation:DesignFlowRate,{n}_V,{n},Occ,AirChanges/Hour,,,,6,Natural,0,1,1,0,0,0,21,,100,,2,,-100,,100,,40;\n")
        else:
            o.append(f"""ZoneControl:Thermostat,{n}_T,{n},CtlT,ThermostatSetpoint:DualSetpoint,Dual;
ZoneControl:Thermostat:OperativeTemperature,{n}_T,Constant,0.5;
ZoneHVAC:EquipmentConnections,{n},{n}_EL,{n}_In,,{n}_Node,{n}_Ret;
ZoneHVAC:EquipmentList,{n}_EL,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,{n}_IL,1,1,,;
NodeList,{n}_In,{n}_Sup;
ZoneHVAC:IdealLoadsAirSystem,{n}_IL,,{n}_Sup,,,50,13,0.015,0.008,NoLimit,,,NoLimit,,,,,ConstantSensibleHeatRatio,0.75,None,OA,,None,NoEconomizer,None,0,0;
""")
    if p['hvac']=='nv': pass
    o.append("""Output:Variable,*,Zone Ideal Loads Zone Total Cooling Energy,Hourly;
Output:Variable,*,Zone Ideal Loads Zone Total Heating Energy,Hourly;
Output:Variable,*,Zone Ideal Loads Supply Air Standard Density Volume Flow Rate,Hourly;
Output:Variable,*,Site Outdoor Air Wetbulb Temperature,Hourly;
Output:Variable,*,Zone Lights Electricity Energy,Monthly;
Output:Variable,*,Zone Electric Equipment Electricity Energy,Monthly;
Output:Variable,*,Zone Operative Temperature,Hourly;
Output:Variable,*,Site Outdoor Air Drybulb Temperature,Hourly;
OutputControl:Table:Style,Comma;
""")
    if Tg is not None: o.append("Site:GroundTemperature:BuildingSurface,"+",".join(["%.1f"%Tg]*12)+";\n")
    return ''.join(o)
def ground(epw):
    L=open(epw,errors='ignore').read().splitlines()[8:]
    return float(np.mean([float(x.split(',')[6]) for x in L if x.strip()]))
def run(p,epw,keep=None):
    d=tempfile.mkdtemp(dir=S+'/runs');open(d+'/in.idf','w').write(idf(p,ground(epw)))
    r=subprocess.run([EP,'-w',epw,'-d',d,'-r' ,d+'/in.idf'],capture_output=True,text=True)
    err=open(d+'/eplusout.err').read() if os.path.exists(d+'/eplusout.err') else r.stdout[-2000:]
    if r.returncode!=0 or 'Fatal  **' in err:
        msg=[l for l in err.splitlines() if 'Severe' in l or 'Fatal' in l][:6];shutil.rmtree(d);raise RuntimeError('\n'.join(msg))
    res=parse(d,p)
    if keep: shutil.copytree(d,keep,dirs_exist_ok=True)
    shutil.rmtree(d);return res
def parse(d,p):
    import plant
    rows=list(csv.reader(open(d+'/eplusout.csv')));h=rows[0]
    T_i=[i for i,c in enumerate(h) if 'Operative Temperature' in c and 'TECHO' not in c.upper()];to=[i for i,c in enumerate(h) if 'Outdoor Air Drybulb' in c][0]
    wb=[i for i,c in enumerate(h) if 'Outdoor Air Wetbulb' in c][0]
    cool=[i for i,c in enumerate(h) if 'Ideal Loads Zone Total Cooling' in c];heat=[i for i,c in enumerate(h) if 'Ideal Loads Zone Total Heating' in c];fl=[i for i,c in enumerate(h) if 'Supply Air Standard Density Volume Flow' in c]
    li=[i for i,c in enumerate(h) if 'Zone Lights Electricity' in c];ee=[i for i,c in enumerate(h) if 'Electric Equipment Electricity' in c]
    hourly=[r for r in rows[1:] if r[to]!='' and r[T_i[0]]!='']
    mon=[r for r in rows[1:] if (r[li[0]] not in('',None))]
    def col(rs,idx): return np.array([[float(r[i]) if r[i] else 0 for i in idx] for r in rs]).sum(1)/3.6e6
    L=col(mon,li);E=col(mon,ee)
    def hcol(idx): return np.array([[float(r[i]) if r[i] else 0 for i in idx] for r in hourly]).sum(1) if idx else np.zeros(len(hourly))
    Q=hcol(cool)/3600.0;Qh=hcol(heat)/3600.0;F=hcol(fl);Twb=np.array([float(r[wb]) for r in hourly])
    H=np.array([[float(r[i]) for i in T_i] for r in hourly]);To=np.array([float(r[to]) for r in hourly])
    Tg=float(To.mean());pl,Pch=plant.plant(Q,Twb,Tg,F,Qh)
    # monthly plant electricity for the system actually modelled (calibration uses the chiller plant)
    hrs=np.cumsum([0]+[31,28,31,30,31,30,31,31,30,31,30,31])*24
    if p['hvac']=='nv': Pm=np.zeros(len(Q))
    elif p['hvac']=='chiller': Pm=Pch
    else:
        cap=max(Q.max(),1);Pm=plant.machine(Q,Tg+plant.LOOP_DT*Q/cap+plant.lifetime_drift(plant.DRIFT['base']),plant.COP_GS)+plant.AUX_GS*(Q+Qh)+Qh/plant.COPH_GS
    Pm=Pm+(plant.SFP*F if p['hvac']!='nv' else 0)
    Ce=np.array([Pm[hrs[i]:hrs[i+1]].sum()/1000 for i in range(12)])  # kWh
    Tm=np.convolve(np.r_[To[-720:],To],np.ones(720)/720,'valid')[1:] if len(To)>720 else To
    Tm=np.clip(Tm[:len(To)],10,33.5);lo=0.31*Tm+17.8-3.5;hi=0.31*Tm+17.8+3.5
    A=np.array([z[4] for z in ZONES]);h_=np.arange(len(To))%24;day=(np.arange(len(To))//24)%7  # Jan1=Sunday in RunPeriod
    occ=(h_>=7)&(h_<22)&(day>=1)&(day<=5)
    un=((H<lo[:,None])|(H>hi[:,None]))
    def w(m): return float((m[occ]*A).sum()/A.sum())
    return dict(light=L.sum(),equip=E.sum(),cool_load=Q.sum()/1000,heat_load=Qh.sum()/1000,q_peak=float(Q.max()),
        E_ch=pl['E_ch'],E_fan=pl['E_fan'],E_gs=pl['E_gs_base'],E_gs0=pl['E_gs_none'],E_gs6=pl['E_gs_high'],
        cool_el=Ce.sum(),total=L.sum()+E.sum()+Ce.sum(),monthly=(L+E+Ce).tolist(),
        discomfort=w(un),disc_hot=w(H>hi[:,None]),disc_fix=w((H<20-TOL)|(H>26+TOL)),disc_fix_hot=w(H>26+TOL),disc_fix_raw=w((H<20)|(H>26)),**{f'disc_fix_t{x}':w((H<20-x)|(H>26+x)) for x in (0.05,0.1,0.2,0.5)},n_rows=len(To),Tzone=float(H[occ].mean()))
TOL=0.1  # K; numerical tolerance on the fixed band (ideal loads hold the setpoint to within hundredths of a kelvin)
def record(r,hvac):
    """Fields stored for every run. 'discomfort' is the criterion used in the study: adaptive ASHRAE 55 band for natural
    ventilation, EN 16798-1 Category II fixed band (20-26 C operative) for mechanically conditioned designs."""
    mech=hvac!='nv'
    return dict(cool_load=r['cool_load'],heat_load=r['heat_load'],light=r['light'],equip=r['equip'],E_ch=r['E_ch'],E_gs=r['E_gs'],E_gs0=r['E_gs0'],E_gs6=r['E_gs6'],E_fan=r['E_fan'],
        discomfort=r['disc_fix'] if mech else r['discomfort'],disc_hot=r['disc_fix_hot'] if mech else r['disc_hot'],disc_adapt=r['discomfort'],Tzone=r['Tzone'])
REC=['cool_load','heat_load','light','equip','E_ch','E_gs','E_gs0','E_gs6','E_fan','discomfort','disc_hot','disc_adapt','Tzone']
if __name__=='__main__':
    import time,sys
    for c in ['CDMX','HMO']:
      for h in ['chiller','gshp','nv']:
        p=dict(BASE,hvac=h);t=time.time();r=run(p,f'{S}/work/epw/base/{c}.epw',keep=f'{S}/runs/test_{c}_{h}' if c=='CDMX' and h=='chiller' else None)
        print(c,h,round(time.time()-t,1),'s',{k:round(v,1) for k,v in r.items() if k not in('monthly',)})
