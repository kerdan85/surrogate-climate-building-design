"""Surrogate comparison on the same unseen designs: general vs city-specific MLP (each tuned) and other model families.
Tests: unseen designs, EnergyPlus-verified candidates near the optima, and the hottest climate held out. Design-level bootstrap for differences."""
import sys,json,pickle,os,time;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGB,RandomForestRegressor as RF
from sklearn.multioutput import MultiOutputRegressor as MO
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF,WhiteKernel,ConstantKernel as CK
from sklearn.compose import TransformedTargetRegressor as TT
from surrogate import X,Yt,Yi,mk,tune,S
LIM=195.;CITIES=['CDMX','GDL','CUE','HMO']
df=pd.read_csv(S+'/work/doe.csv');cl=pickle.load(open(S+'/work/clim.pkl','rb'));tid=set(json.load(open(S+'/work/test_ids.json')));SM=json.load(open(S+'/work/surrogate.json'));M=pickle.load(open(S+'/work/models.pkl','rb'))
T=pd.read_csv(S+'/work/verify1.csv');T['mode']=np.where(T.hvac=='nv','nv','mech');T['idx']=np.arange(len(T));T=T.rename(columns={'lab':'lab'})
T[['sc','year']]=T[['sc','year']]
def families():
    return dict(linear=lambda:make_pipeline(StandardScaler(),LinearRegression()),
      quadratic=lambda:make_pipeline(StandardScaler(),PolynomialFeatures(2),LinearRegression()),
      rf=lambda:make_pipeline(StandardScaler(),RF(300,random_state=0,n_jobs=2,min_samples_leaf=2)),
      gbm=lambda:MO(HGB(random_state=0)),
      gp=lambda:TT(regressor=make_pipeline(StandardScaler(),GP(CK(1.)*RBF(np.ones(17)*3,(1e-1,1e3))+WhiteKernel(1e-2,(1e-6,1)),normalize_y=False,random_state=0,n_restarts_optimizer=0)),transformer=StandardScaler()))
def ens(hp,XX,YY,n=5): return [mk(**hp,seed=s).fit(XX,YY) for s in range(n)]
def predict(e,XX): return np.mean([m.predict(XX) for m in e],0)
rows=[];preds={};hps={};times={}
for mode in ['mech','nv']:
    names=['cool_load','discomfort'] if mode=='mech' else ['discomfort','disc_hot'];d=df[df['mode']==mode].reset_index(drop=True);te=d.idx.isin(tid).values;tr=~te
    XX=X(d,cl);YY=Yt(d,mode);hot=((d.sc=='ssp585')&(d.year==2080)).values
    Tm=T[T['mode']==mode].reset_index(drop=True);XT=X(Tm,cl);AT=Yi(Yt(Tm,mode) if mode=='mech' else np.c_[np.sqrt(Tm.discomfort),np.sqrt(Tm.disc_hot),Tm.light/1e5],mode)
    P={};PV={};PH={}
    P['general']=predict(M[mode]['ens'],XX[te]);PV['general']=predict(M[mode]['ens'],XT);times['general_'+mode]=SM[mode]['train_s']
    PH['general']=mk(**SM[mode]['hp']).fit(XX[tr&~hot],YY[tr&~hot]).predict(XX[te&hot])
    pc=np.zeros_like(YY[te]);pv=np.zeros_like(PV['general']);ph=np.zeros_like(YY[te&hot]);hps[mode]={};t0=time.time()
    for c in CITIES:
        k=(d.city==c).values;tun=tr&k&~hot
        hp,st=tune(XX[tun],YY[tun],d.idx.values[tun],n_trials=40,timeout=420,seed=1);hps[mode][c]=dict(hp=hp,cv=st.best_value,trials=len(st.trials));print(mode,c,hp,round(st.best_value,3),flush=True)
        e=ens(hp,XX[tr&k],YY[tr&k]);pc[(d.city[te]==c).values]=predict(e,XX[te&k]);kv=(Tm.city==c).values
        if kv.any(): pv[kv]=predict(e,XT[kv])
        ph[(d.city[te&hot]==c).values]=mk(**hp).fit(XX[tr&k&~hot],YY[tr&k&~hot]).predict(XX[te&hot&k])
    P['city']=pc;PV['city']=pv;PH['city']=ph;times['city_'+mode]=time.time()-t0
    for n,f in families().items():
        t0=time.time();m=f().fit(XX[tr],YY[tr]);times[n+'_'+mode]=time.time()-t0;P[n]=m.predict(XX[te]);PV[n]=m.predict(XT);PH[n]=f().fit(XX[tr&~hot],YY[tr&~hot]).predict(XX[te&hot]);print(mode,n,round(times[n+'_'+mode]),flush=True)
    A=Yi(YY[te],mode);AH=Yi(YY[te&hot],mode);G=d.idx.values[te];C=d.city.values[te]
    dv=Tm.discomfort.values
    for mdl in P:
        Q=Yi(P[mdl],mode);QV=Yi(PV[mdl],mode);QH=Yi(PH[mdl],mode)
        for j,n in enumerate(names):
            e=Q[:,j]-A[:,j];r=dict(mode=mode,model=mdl,output=n,test='unseen',city='all',cv=float(np.sqrt((e**2).mean())/A[:,j].mean()*100),mae=float(abs(e).mean()),r2=float(1-(e**2).sum()/((A[:,j]-A[:,j].mean())**2).sum()),bias=float(e.mean()/A[:,j].mean()*100));rows.append(r)
            for c in CITIES:
                s=C==c;rows.append(dict(mode=mode,model=mdl,output=n,test='unseen',city=c,cv=float(np.sqrt((e[s]**2).mean())/A[s,j].mean()*100),mae=float(abs(e[s]).mean())))
            eh=QH[:,j]-AH[:,j];rows.append(dict(mode=mode,model=mdl,output=n,test='hottest',city='all',cv=float(np.sqrt((eh**2).mean())/AH[:,j].mean()*100),mae=float(abs(eh).mean())))
        ii=0 if mode=='mech' else None
        if mode=='mech': ev=QV[:,0]-Tm.cool_load.values;rows.append(dict(mode=mode,model=mdl,output='cool_load',test='candidates',city='all',cv=float(np.sqrt((ev**2).mean())/Tm.cool_load.mean()*100),mae=float(abs(ev).mean())))
        qd=QV[:,1] if mode=='mech' else QV[:,0];rows.append(dict(mode=mode,model=mdl,output='discomfort',test='candidates',city='all',cv=float(np.sqrt(((qd-dv)**2).mean())/dv.mean()*100),mae=float(abs(qd-dv).mean()),acc=float(((qd<=LIM)==(dv<=LIM)).mean()),fp=int(((qd<=LIM)&(dv>LIM)).sum()),fn=int(((qd>LIM)&(dv<=LIM)).sum()),n=len(dv)))
    # paired design-level bootstrap: city-specific minus general, MAE
    rng=np.random.default_rng(0);ug=np.unique(G);Qg=Yi(P['general'],mode);Qc=Yi(P['city'],mode);boot={}
    for j,n in enumerate(names):
        dif=[]
        for _ in range(2000):
            sg=rng.choice(ug,len(ug));idx=np.concatenate([np.where(G==g)[0] for g in sg]);dif.append(abs(Qc[idx,j]-A[idx,j]).mean()-abs(Qg[idx,j]-A[idx,j]).mean())
        boot[n]=[float(np.percentile(dif,2.5)),float(np.mean(dif)),float(np.percentile(dif,97.5))]
    hps[mode]['bootstrap_city_minus_general_MAE']=boot;print(mode,boot,flush=True)
pd.DataFrame(rows).to_csv(S+'/work/compare.csv',index=False);json.dump(dict(hp=hps,times=times),open(S+'/work/compare.json','w'),indent=1,default=float)
print(pd.DataFrame(rows).query("city=='all'").pivot_table(index=['mode','output','test'],columns='model',values='cv').round(1).to_string())
