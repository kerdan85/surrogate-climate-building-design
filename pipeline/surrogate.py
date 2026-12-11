import sys,json,os,time,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor as TT
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.multioutput import MultiOutputRegressor as MO
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def climate_table():
    rows={}
    for c in ['CDMX','GDL','CUE','HMO']:
        for sc,y,f in [('current',2022,f'{S}/work/epw/base/{c}.epw')]+[(s,yy,f'{S}/work/epw/future/{c}_{s}_{yy}.epw') for s in ['ssp126','ssp245','ssp370','ssp585'] for yy in (2050,2080)]:
            L=[l.split(',') for l in open(f,errors='ignore').read().splitlines()[8:] if l.strip()]
            T=np.array([float(r[6]) for r in L]);G=np.array([float(r[13]) for r in L]);Tp=np.array([float(r[7]) for r in L])
            rows[(c,sc,y)]=dict(meanT=T.mean(),cdd18=np.clip(T-18,0,None).sum()/24,hdd18=np.clip(18-T,0,None).sum()/24,t95=np.percentile(T,95),t05=np.percentile(T,5),ghi=G.sum()/1000,tdp=Tp.mean())
    return rows
CF=['meanT','cdd18','hdd18','t95','t05','ghi','tdp']
def X(df,cl):
    th=np.deg2rad(df.orient.values)
    a=np.c_[df.wwr,df.setpoint,df.lpd,df.ach,np.sin(th),np.cos(th),(df.wall=='code')*1,(df.wall=='sota')*1,(df.glazing=='double')*1,(df.glazing=='triple')*1]
    c=np.array([[cl[(r.city,r.sc,r.year)][k] for k in CF] for r in df[['city','sc','year']].itertuples()])
    return np.c_[a,c].astype(float)
def Yt(df,mode):
    return np.c_[df.cool_load/1e6,np.sqrt(df.discomfort),df.light/1e5,df.E_ch/1e5,df.E_gs/1e5,df.E_fan/1e5] if mode=='mech' else np.c_[np.sqrt(df.discomfort),np.sqrt(df.disc_hot),df.light/1e5]
def Yi(y,mode):
    y=np.array(y);return np.c_[y[:,0]*1e6,np.clip(y[:,1],0,None)**2,y[:,2]*1e5,y[:,3]*1e5,y[:,4]*1e5,y[:,5]*1e5] if mode=='mech' else np.c_[np.clip(y[:,0],0,None)**2,np.clip(y[:,1],0,None)**2,y[:,2]*1e5]
def mk(hidden,alpha,lr,activation='relu',batch=200,seed=0,max_iter=3000,tol=1e-5):
    return TT(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=tuple(hidden),alpha=alpha,learning_rate_init=lr,activation=activation,batch_size=batch,max_iter=max_iter,early_stopping=False,random_state=seed,tol=tol)),transformer=StandardScaler())
def _fold(hp,XX,YY,a,b):
    # error on standardised targets, so that no single output dominates the tuning
    m=mk(**hp).fit(XX[a],YY[a]);sd=YY[a].std(0);k=sd>1e-9  # constant outputs (e.g. zero mechanical discomfort) are left out
    return float(np.sqrt((((m.predict(XX[b])[:,k]-YY[b][:,k])/sd[k])**2).mean()))
def tune(XX,YY,G,n_trials=100,timeout=1800,seed=0):
    """Outer level of the nested optimisation: Bayesian (TPE) search of MLP hyperparameters, scored by 3-fold CV grouped by design."""
    import optuna;from joblib import Parallel,delayed
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds=list(GroupKFold(3).split(XX,groups=G))
    def hp_of(t):
        n=t.suggest_int('layers',1,3);w=t.suggest_categorical('width',[16,32,64,128,256])
        return dict(hidden=[w]*n,alpha=t.suggest_float('alpha',1e-6,1e-1,log=True),lr=t.suggest_float('lr',1e-4,1e-2,log=True),activation=t.suggest_categorical('activation',['relu','tanh']),batch=t.suggest_categorical('batch',[32,64,128,256]))
    def obj(t):
        hp=hp_of(t);return float(np.mean(Parallel(n_jobs=2)(delayed(_fold)(hp,XX,YY,a,b) for a,b in folds)))
    st=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed))
    st.enqueue_trial(dict(layers=2,width=64,alpha=1e-3,lr=1e-3,activation='relu',batch=128))  # reference configuration
    st.optimize(obj,n_trials=n_trials,timeout=timeout)
    b=st.best_params;hp=dict(hidden=[b['width']]*b['layers'],alpha=b['alpha'],lr=b['lr'],activation=b['activation'],batch=b['batch'])
    return hp,st
def metr(a,p):
    if np.abs(a).max()<1e-9: return dict(cvrmse=None,r2=None,mae=float(np.abs(a-p).mean()),bias=None,constant=True)
    return dict(cvrmse=float(np.sqrt(((a-p)**2).mean())/a.mean()*100),r2=float(1-((a-p)**2).sum()/((a-a.mean())**2).sum()),mae=float(np.abs(a-p).mean()),bias=float((p-a).mean()/a.mean()*100))
if __name__=='__main__':
    df=pd.read_csv(S+'/work/doe.csv');cl=climate_table();pickle.dump(cl,open(S+'/work/clim.pkl','wb'))
    rng=np.random.default_rng(0);out={};models={}
    ids=np.unique(df.idx);test_ids=set(rng.choice(ids,int(0.15*len(ids)),replace=False))
    json.dump(sorted(int(i) for i in test_ids),open(S+'/work/test_ids.json','w'))
    for mode in ['mech','nv']:
        d=df[df['mode']==mode].reset_index(drop=True);tr=~d.idx.isin(test_ids);te=~tr
        XX=X(d,cl);YY=Yt(d,mode);G=d.idx.values
        # the hottest scenario and the test designs stay out of the tuning, so both tests remain unseen
        tun=(tr&~((d.sc=='ssp585')&(d.year==2080))).values
        t=time.time();g,st=tune(XX[tun],YY[tun],G[tun]);hpo_s=time.time()-t
        st.trials_dataframe().to_csv(f'{S}/work/hpo_{mode}.csv',index=False)
        print(mode,'HPO',len(st.trials),'trials',round(hpo_s),'s; reference',round(st.trials[0].value,4),'best',round(st.best_value,4),g,flush=True)
        t=time.time();ens=[mk(**g,seed=s).fit(XX[tr],YY[tr]) for s in range(5)];tt=time.time()-t
        models[mode]=dict(ens=ens,hp=g)
        P=Yi(np.mean([m.predict(XX[te]) for m in ens],0),mode);A=Yi(YY[te],mode)
        names=['cool_load','discomfort','light','E_ch','E_gs','E_fan'] if mode=='mech' else ['discomfort','disc_hot','light']
        o=dict(hp=g,hpo=dict(trials=len(st.trials),seconds=hpo_s,reference_cv=st.trials[0].value,best_cv=st.best_value),n_train=int(tr.sum()),n_test=int(te.sum()),train_s=tt,hold_out={},by_city={},extrap={},loco={},base={})
        for i,n in enumerate(names):
            o['hold_out'][n]=metr(A[:,i],P[:,i])
            o['by_city'][n]={c:metr(A[d.city[te]==c,i],P[d.city[te]==c,i]) for c in d.city.unique()}
        # baselines
        lin=make_pipeline(StandardScaler(),LinearRegression()).fit(XX[tr],YY[tr]);o['base']['linear']=metr(A[:,0],Yi(lin.predict(XX[te]),mode)[:,0])
        hg=MO(HGB(random_state=0)).fit(XX[tr],YY[tr]);o['base']['gbm']=metr(A[:,0],Yi(hg.predict(XX[te]),mode)[:,0])
        # extrapolation: hold out hottest scenario, train on rest
        ex=(d.sc=='ssp585')&(d.year==2080);m=mk(**g).fit(XX[~ex&tr],YY[~ex&tr]);ee=ex&te;Pe=Yi(m.predict(XX[ee]),mode);Ae=Yi(YY[ee],mode)
        for i,n in enumerate(names): o['extrap'][n]=metr(Ae[:,i],Pe[:,i])
        # leave-one-city-out
        for c in d.city.unique():
            cc=d.city==c;m=mk(**g).fit(XX[~cc&tr],YY[~cc&tr]);ee=cc&te;Pe=Yi(m.predict(XX[ee]),mode);Ae=Yi(YY[ee],mode)
            o['loco'][c]={n:metr(Ae[:,i],Pe[:,i]) for i,n in enumerate(names)}
        t=time.time();n=20000;_=np.mean([m.predict(np.repeat(XX[:1],n,0)) for m in ens],0);o['ms_per_eval']=(time.time()-t)/n*1e3
        out[mode]=o;print(json.dumps({k:o[k] for k in('hp','n_train','n_test','hold_out','base','extrap','ms_per_eval')})[:1400],flush=True);print('LOCO',{c:round(o['loco'][c][names[0]]['cvrmse'],1) for c in o['loco']},flush=True)
    json.dump(out,open(S+'/work/surrogate.json','w'),indent=1);pickle.dump(models,open(S+'/work/models.pkl','wb'))
