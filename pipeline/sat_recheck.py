"""R2 (reviewers 3 and 4). Re-simulation of the as-built, selected, regret-based robust and directly optimised robust
designs of every city in all nine climates, with hourly zone output, in two variants:
  base: the model as used in the study (occupied hours = weekdays 7:00-22:00);
  sat:  the library also open on Saturdays 8:00-14:00 at 5% of the weekday occupancy, with cooling available, natural
        ventilation operating as on weekdays, and Saturday hours counted as occupied (lighting and equipment keep the
        calibrated Saturday profile).
For each design and climate it reports thermal discomfort as defined in the study (area-weighted occupied hours outside
the band: EN 16798-1 Cat. II for mechanical designs, ASHRAE 55 adaptive for natural ventilation), the same with Saturdays,
the zone-by-zone hours, area-weighted degree-hours outside the band, and the longest continuous run of occupied hours
outside the band. Resumable: rows already in work/sat_recheck.csv are skipped."""
import sys,os,csv,time,shutil,subprocess,tempfile;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,model
from doe import CAL,S
from crosstest import ep,CLS
SAT_OCC=0.05
OUT=S+'/work/sat_recheck.csv'
ZN=[z[0] for z in model.ZONES];A=np.array([z[4] for z in model.ZONES])
def idf_variant(p,Tg,sat):
    s=model.idf(p,Tg)
    if not sat: return s
    lines=s.split('\n')
    occ=[l for l in model.idf(dict(p,sat=SAT_OCC),Tg).split('\n') if l.startswith('Schedule:Compact,Occ,')][0]
    vent=[l for l in model.idf(dict(p,sat=1.0),Tg).split('\n') if l.startswith('Schedule:Compact,Occ,')][0].replace('Schedule:Compact,Occ,','Schedule:Compact,Vent,')
    out=[]
    for l in lines:
        if l.startswith('Schedule:Compact,Occ,'): out+= [occ,vent];continue
        if l.startswith('Schedule:Compact,Clg,'):
            sp=l.split('Until: 22:00,')[1].split(',')[0]
            l=l.replace('For: AllOtherDays,Until: 24:00,28;',f'For: Saturday,Until: 8:00,28,Until: 14:00,{sp},Until: 24:00,28,For: AllOtherDays,Until: 24:00,28;')
        if l.startswith('ZoneVentilation:DesignFlowRate,'): l=l.replace(',Occ,AirChanges/Hour',',Vent,AirChanges/Hour')
        out.append(l)
    return '\n'.join(out)
def spells(bad,occ):
    """Longest run of consecutive occupied hours that are all outside the band (a run ends at any unoccupied hour)."""
    best=np.zeros(bad.shape[1]);cur=np.zeros(bad.shape[1])
    for t in range(bad.shape[0]):
        if not occ[t]: cur[:]=0;continue
        cur=np.where(bad[t],cur+1,0);best=np.maximum(best,cur)
    return best
def metrics(d,p):
    rows=list(csv.reader(open(d+'/eplusout.csv')));h=rows[0]
    T_i=[i for i,c in enumerate(h) if 'Operative Temperature' in c and 'TECHO' not in c.upper()];to=[i for i,c in enumerate(h) if 'Outdoor Air Drybulb' in c][0]
    hourly=[r for r in rows[1:] if r[to]!='' and r[T_i[0]]!='']
    H=np.array([[float(r[i]) for i in T_i] for r in hourly]);To=np.array([float(r[to]) for r in hourly])
    names=[h[i].split(':')[0].strip() for i in T_i]
    assert [n.upper() for n in names]==[z.upper() for z in ZN],names
    Tm=np.convolve(np.r_[To[-720:],To],np.ones(720)/720,'valid')[1:] if len(To)>720 else To
    Tm=np.clip(Tm[:len(To)],10,33.5)
    if p['hvac']=='nv': lo=(0.31*Tm+17.8-3.5)[:,None];hi=(0.31*Tm+17.8+3.5)[:,None]
    else: lo=np.full((len(To),1),20-model.TOL);hi=np.full((len(To),1),26+model.TOL)
    hr=np.arange(len(To))%24;day=(np.arange(len(To))//24)%7  # Jan 1 = Sunday in RunPeriod
    wd=(hr>=7)&(hr<22)&(day>=1)&(day<=5);sa=(hr>=8)&(hr<14)&(day==6);al=wd|sa
    bad=(H<lo)|(H>hi);exc=np.clip(H-hi,0,None)+np.clip(lo-H,0,None);hot=np.clip(H-hi,0,None)
    aw=lambda v:float((v*A).sum()/A.sum())
    zh=bad[wd].sum(0)
    sp_wd=spells(bad,wd);sp_al=spells(bad,al)
    return dict(hrs_wd=aw(bad[wd].sum(0)),hrs_sat=aw(bad[sa].sum(0)),hrs_all=aw(bad[al].sum(0)),occ_wd=int(wd.sum()),occ_all=int(al.sum()),
        zone_min=float(zh.min()),zone_max=float(zh.max()),zone_max_name=ZN[int(zh.argmax())],**{f'zone_{z}':float(v) for z,v in zip(ZN,zh)},
        dh_wd=aw(exc[wd].sum(0)),dh_hot_wd=aw(hot[wd].sum(0)),dh_all=aw(exc[al].sum(0)),
        spell_wd_max=float(sp_wd.max()),spell_wd_aw=aw(sp_wd),spell_all_max=float(sp_al.max()),spell_all_aw=aw(sp_al),
        Tmax_occ=float(H[al].max()),Tmin_occ=float(H[al].min()))
def job(a):
    c,lab,d,sc,y,var=a
    p=dict(model.BASE,**CAL);p.update(d)
    epw=ep(c,sc,y);dd=tempfile.mkdtemp(dir=S+'/runs');open(dd+'/in.idf','w').write(idf_variant(p,model.ground(epw),var=='sat'))
    t=time.time();r=subprocess.run([model.EP,'-w',epw,'-d',dd,'-r',dd+'/in.idf'],capture_output=True,text=True);dt=time.time()-t
    err=open(dd+'/eplusout.err').read() if os.path.exists(dd+'/eplusout.err') else r.stdout[-2000:]
    if r.returncode!=0 or 'Fatal  **' in err:
        shutil.rmtree(dd);return dict(city=c,design=lab,sc=sc,year=y,variant=var,error=' | '.join(l for l in err.splitlines() if 'Severe' in l or 'Fatal' in l)[:500])
    base=model.record(model.parse(dd,p),p['hvac']);m=metrics(dd,p);shutil.rmtree(dd)
    return dict(city=c,design=lab,sc=sc,year=y,variant=var,hvac=p['hvac'],runtime_s=dt,**{k:base[k] for k in model.REC},**m)
def designs():
    x=pd.read_csv(S+'/work/cross.csv');rd=pd.read_csv(S+'/work/robust_direct.csv');rd=rd[rd.lab=='direct_max'].rename(columns={'lab':'design'})
    D=pd.concat([x,rd])[['city','design','wwr','setpoint','wall','lpd','orient','ach','glazing','hvac']].drop_duplicates(['city','design'])
    return D
if __name__=='__main__':
    D=designs();done=set()
    if os.path.exists(OUT):
        o=pd.read_csv(OUT);done={(r.city,r.design,r.sc,int(r.year),r.variant) for r in o.itertuples()}
    J=[(r.city,r.design,{k:getattr(r,k) for k in ('wwr','setpoint','wall','lpd','orient','ach','glazing','hvac')},sc,y,var)
       for var in ('base','sat') for r in D.itertuples() for sc,y in CLS if (r.city,r.design,sc,y,var) not in done]
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    print(len(D),'designs;',len(J),'runs to do',flush=True)
    os.makedirs(S+'/runs',exist_ok=True);new=not os.path.exists(OUT);cols=None
    with mp.Pool(2) as P:
        for i,r in enumerate(P.imap_unordered(job,J,chunksize=1)):
            if 'error' in r: print('ERROR',r,flush=True);continue
            if cols is None:
                cols=list(pd.read_csv(OUT,nrows=0).columns) if not new else list(r.keys())
                if new: open(OUT,'w').write(','.join(cols)+'\n')
            with open(OUT,'a',newline='') as f: csv.writer(f).writerow([r.get(k,'') for k in cols])
            if i%50==0: print(i,r['city'],r['design'],r['sc'],r['year'],r['variant'],round(r.get('runtime_s',0),1),flush=True)
    print('DONE',flush=True)
