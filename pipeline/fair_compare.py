"""R1, reviewer comments 5, 6 and 10. Equal tuning effort for every surrogate family:
 - general MLP (from surrogate.py, 100 TPE trials), city-specific MLPs (100 TPE trials per city and mode),
 - XGBoost (100 TPE trials), Gaussian process (kernel family chosen by grouped CV, hyperparameters by marginal
   likelihood with restarts on a 1500-row subsample, final fit on all training rows with the learned kernel),
 - the untuned reference MLP. All use the same training rows, grouped 3-fold CV and the same tuning objective
   (RMSE on standardised targets); the hottest scenario and the test designs stay out of the tuning."""
import os,sys,json,pickle,time;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import optuna;optuna.logging.set_verbosity(optuna.logging.WARNING)
from joblib import Parallel,delayed
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor as TT
from sklearn.multioutput import MultiOutputRegressor as MO
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF,Matern,RationalQuadratic as RQ,WhiteKernel,ConstantKernel as CK
from xgboost import XGBRegressor
from surrogate import X,Yt,Yi,mk,S
CITIES=['CDMX','GDL','CUE','HMO'];REF=dict(hidden=[64,64],alpha=1e-3,lr=1e-3,activation='relu',batch=128)
def score(build,XX,YY,folds,n_jobs=2):
    def one(a,b):
        m=build().fit(XX[a],YY[a]);sd=YY[a].std(0);k=sd>1e-9;return float(np.sqrt((((m.predict(XX[b])[:,k]-YY[b][:,k])/sd[k])**2).mean()))
    return float(np.mean(Parallel(n_jobs=n_jobs)(delayed(one)(a,b) for a,b in folds)))
def tune_mlp(XX,YY,G,n=100,timeout=1500,seed=1):
    folds=list(GroupKFold(3).split(XX,groups=G))
    def hp_of(t):
        k=t.suggest_int('layers',1,3);w=t.suggest_categorical('width',[16,32,64,128,256])
        return dict(hidden=[w]*k,alpha=t.suggest_float('alpha',1e-6,1e-1,log=True),lr=t.suggest_float('lr',1e-4,1e-2,log=True),activation=t.suggest_categorical('activation',['relu','tanh']),batch=t.suggest_categorical('batch',[32,64,128,256]))
    st=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed));st.enqueue_trial(dict(layers=2,width=64,alpha=1e-3,lr=1e-3,activation='relu',batch=128))
    st.optimize(lambda t:(lambda h:score(lambda:mk(**h),XX,YY,folds))(hp_of(t)),n_trials=n,timeout=timeout);b=st.best_params
    return dict(hidden=[b['width']]*b['layers'],alpha=b['alpha'],lr=b['lr'],activation=b['activation'],batch=b['batch']),st
def xgb(hp): return MO(XGBRegressor(n_jobs=1,random_state=0,tree_method='hist',**hp))
def tune_xgb(XX,YY,G,n=100,timeout=1800,seed=1):
    folds=list(GroupKFold(3).split(XX,groups=G))
    def hp_of(t): return dict(n_estimators=t.suggest_int('n_estimators',100,1500,log=True),max_depth=t.suggest_int('max_depth',2,10),learning_rate=t.suggest_float('learning_rate',0.01,0.3,log=True),subsample=t.suggest_float('subsample',0.5,1.0),colsample_bytree=t.suggest_float('colsample_bytree',0.4,1.0),min_child_weight=t.suggest_float('min_child_weight',0.5,20,log=True),reg_lambda=t.suggest_float('reg_lambda',1e-3,10,log=True))
    st=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(lambda t:(lambda h:score(lambda:xgb(h),XX,YY,folds))(hp_of(t)),n_trials=n,timeout=timeout)
    return hp_of(optuna.trial.FixedTrial(st.best_params)),st
KERN={'rbf':lambda d:CK(1.)*RBF(np.ones(d),(1e-2,1e3)),'matern25':lambda d:CK(1.)*Matern(np.ones(d),(1e-2,1e3),nu=2.5),'matern15':lambda d:CK(1.)*Matern(np.ones(d),(1e-2,1e3),nu=1.5),'rq':lambda d:CK(1.)*RQ(1.0,1.0)}
def gp(kernel,opt=True,restarts=2): return TT(regressor=make_pipeline(StandardScaler(),GP(kernel+WhiteKernel(1e-2,(1e-6,1)),optimizer='fmin_l_bfgs_b' if opt else None,n_restarts_optimizer=restarts if opt else 0,random_state=0)),transformer=StandardScaler())
def tune_gp(XX,YY,G,nsub=1500,seed=1):
    rng=np.random.default_rng(seed);sub=rng.choice(len(XX),min(nsub,len(XX)),replace=False);folds=list(GroupKFold(3).split(XX[sub],groups=G[sub]));res={}
    for k,f in KERN.items(): res[k]=score(lambda:gp(f(XX.shape[1]),restarts=1),XX[sub],YY[sub],folds)
    best=min(res,key=res.get);m=gp(KERN[best](XX.shape[1]),restarts=3).fit(XX[sub],YY[sub]);return best,m.regressor_[-1].kernel_,res
def fit_gp_fixed(kernel,XX,YY): return gp(kernel,opt=False).fit(XX,YY)
if __name__=='__main__':
    df=pd.read_csv(S+'/work/doe.csv');cl=pickle.load(open(S+'/work/clim.pkl','rb'));tid=set(json.load(open(S+'/work/test_ids.json')));SM=json.load(open(S+'/work/surrogate.json'))
    MODELS={};INFO={}
    for mode in ['mech','nv']:
        d=df[df['mode']==mode].reset_index(drop=True);tr=(~d.idx.isin(tid)).values;hot=((d.sc=='ssp585')&(d.year==2080)).values;tun=tr&~hot
        XX=X(d,cl);YY=Yt(d,mode);G=d.idx.values;MODELS[mode]={};INFO[mode]={}
        def ck(key,fn):
            # per-model checkpoint, so a long run can resume after an interruption
            f=f"{S}/work/fair_ckpt/{mode}_{key}.pkl"
            if os.path.exists(f): m,i=pickle.load(open(f,'rb'))
            else: m,i=fn();pickle.dump((m,i),open(f,'wb'))
            MODELS[mode][key]=m
            if i is not None:
                if key.startswith('city_'): INFO[mode].setdefault('city',{})[key[5:]]=i
                else: INFO[mode][key]=i
            print(mode,key,i,flush=True)
        ck('reference',lambda:(dict(ens=[mk(**REF,seed=s).fit(XX[tr],YY[tr]) for s in range(5)]),None))
        def f_xgb():
            t=time.time();hp,st=tune_xgb(XX[tun],YY[tun],G[tun]);return dict(ens=[xgb(hp).fit(XX[tr],YY[tr])]),dict(hp=hp,cv=st.best_value,trials=len(st.trials),s=time.time()-t)
        ck('xgb',f_xgb)
        def f_gp():
            t=time.time();k,kern,res=tune_gp(XX[tun],YY[tun],G[tun]);return dict(ens=[fit_gp_fixed(kern,XX[tr],YY[tr])]),dict(family=k,kernel=str(kern),cv=res,s=time.time()-t)
        ck('gp',f_gp)
        INFO[mode].setdefault('city',{})
        for c in CITIES:
            def f_city(c=c):
                kk=(d.city==c).values;t=time.time();hp,st=tune_mlp(XX[tun&kk],YY[tun&kk],G[tun&kk])
                return dict(ens=[mk(**hp,seed=s).fit(XX[tr&kk],YY[tr&kk]) for s in range(5)]),dict(hp=hp,cv=st.best_value,trials=len(st.trials),s=time.time()-t)
            ck('city_'+c,f_city)
        INFO[mode]['general']=dict(hp=SM[mode]['hp'],cv=SM[mode]['hpo']['best_cv'],trials=SM[mode]['hpo']['trials'],s=SM[mode]['hpo']['seconds'])
        pickle.dump(MODELS,open(S+'/work/models_fair.pkl','wb'));json.dump(INFO,open(S+'/work/fair_info.json','w'),indent=1,default=str)
