import sys,json,pickle,time,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import econ
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from surrogate import X,Yi,CF
M=pickle.load(open(S+'/work/models.pkl','rb'));CL=pickle.load(open(S+'/work/clim.pkl','rb'))
doe=pd.read_csv(S+'/work/doe.csv');KL=(doe.light/doe.lpd).median();EQ=doe.equip.median();print('kL',KL,'EQ',EQ)
WALL=['none','code','sota'];GLZ=['single','double','triple'];HV=['chiller','gshp','nv']
LO=np.array([20,22,3,0,0.1,0,0,0],float)  # wwr, setpoint, lpd, orient, ach, wall, glazing, hvac
HI=np.array([90,26,8,360,1.5,2.999,2.999,2.999],float)
LIMIT=195.0  # 5% of about 3,900 occupied hours
def decode(x):
    return pd.DataFrame(dict(wwr=x[:,0],setpoint=x[:,1],lpd=x[:,2],orient=x[:,3],ach=x[:,4],wall=[WALL[int(i)] for i in x[:,5]],glazing=[GLZ[int(i)] for i in x[:,6]],hvac=[HV[int(i)] for i in x[:,7]]))
def pred(df,clim):
    c,sc,y=clim;d=df.copy();d['city'],d['sc'],d['year']=c,sc,y
    cool=np.zeros(len(d));dis=np.zeros(len(d));li=np.zeros(len(d));pl=np.zeros(len(d))
    for mode,mask in (('mech',d.hvac!='nv'),('nv',d.hvac=='nv')):
        if mask.sum()==0: continue
        XX=X(d[mask],CL);yy=np.mean([m.predict(XX) for m in M[mode]['ens']],0);o=Yi(yy,mode)
        if mode=='mech':
            cool[mask]=o[:,0];dis[mask]=o[:,1];hv=d.hvac[mask].values
            pl[mask]=np.where(hv=='chiller',o[:,3],o[:,4])+o[:,5]
        else: dis[mask]=o[:,0]
        li[mask]=o[:,2]
    pred.cool=cool
    return pl,dis,li
def objectives(df,pl,light,ef=econ.EF,r=econ.DISC,t=econ.TARIFF):
    """pl: annual plant electricity (kWh, chiller or GSHP plant plus fans; zero for natural ventilation)."""
    E=np.asarray(light)+EQ+np.asarray(pl)
    cx=np.array([econ.capex(a,b,c,h,l) for a,b,c,h,l in zip(df.wwr,df.wall,df.glazing,df.hvac,df.lpd)])
    emb=np.array([econ.embodied(a,b,c) for a,b,c in zip(df.wwr,df.wall,df.glazing)])
    lc=np.array([econ.lcc(cx[i],E[i],df.hvac.iloc[i],r,t) for i in range(len(df))]);ca=econ.lcca(emb,E,ef)
    return E,lc,ca
class P(Problem):
    def __init__(s,clim): s.clim=clim;super().__init__(n_var=8,n_obj=3,xl=LO,xu=HI)
    def _evaluate(s,x,out,*a,**k):
        d=decode(x);c,dis,li=pred(d,s.clim);E,lc,ca=objectives(d,c,li);out['F']=np.c_[lc/1e6,ca/1e6,dis]
def select(F):
    ok=F[:,2]<=LIMIT
    if ok.sum()==0: ok=F[:,2]<=np.percentile(F[:,2],5)
    G=F[ok,:2];n=(G-G.min(0))/(np.ptp(G,0)+1e-9);i=np.where(ok)[0][np.argmin(np.sqrt((n**2).sum(1)))];return i
def rank(F):
    ok=F[:,2]<=LIMIT*1.2
    if ok.sum()<5: ok=F[:,2]<=np.percentile(F[:,2],20)
    idx=np.where(ok)[0];G=F[idx,:2];n=(G-G.min(0))/(np.ptp(G,0)+1e-9);return idx[np.argsort(np.sqrt((n**2).sum(1)))]
if __name__=='__main__':
    clims=[('current',2022)]+[(s,y) for s in ['ssp126','ssp245','ssp370','ssp585'] for y in (2050,2080)]
    res={}
    for city in ['CDMX','GDL','CUE','HMO']:
        t0=time.time();par={};cand={}
        for sc,y in clims:
            r=minimize(P((city,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=1,verbose=False)
            F,Xo=r.F,r.X;par[f'{sc}_{y}']=dict(F=F.tolist(),X=Xo.tolist());cand[f'{sc}_{y}']=Xo[rank(F)[:15]].tolist()
        res[city]=dict(clims=[f'{a}_{b}' for a,b in clims],pareto=par,cand=cand);print(city,round(time.time()-t0),flush=True)
    json.dump(dict(res=res,KL=KL,EQ=EQ),open(S+'/work/opt.json','w'))
