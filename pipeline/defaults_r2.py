"""R2 (reviewer 2): sensitivity of the decision-level test to the untuned baseline. Alternative untuned network
configurations, a lightly tuned network (10 TPE trials) and the tuned configuration without ensembling each drive NSGA-II
for the 36 cases and three seeds; each surrogate-only selection is simulated in EnergyPlus, as in decision_fair.py.
Writes work/defaults_info.json (configurations, test-set accuracy, CV score) and work/decision_defaults.csv."""
import sys,json,os,time,csv;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
import optimise as O
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from sklearn.model_selection import GroupKFold
from surrogate import X,Yt,Yi,mk,metr,tune
from verify import job,tab,CLS,S
SJ=json.load(open(S+'/work/surrogate.json'))
def cfgs(mode):
    return {
     'sk_default':dict(hp=dict(hidden=[100],alpha=1e-4,lr=1e-3,activation='relu',batch=200,max_iter=200,tol=1e-4),n=5,
                       note='scikit-learn MLPRegressor defaults: one layer of 100 ReLU neurons, alpha 1e-4, learning rate 1e-3, batch 200, 200 epochs'),
     'small_relu':dict(hp=dict(hidden=[32,32],alpha=1e-3,lr=1e-3,activation='relu',batch=128),n=5,note='two layers of 32 ReLU neurons'),
     'deep_tanh':dict(hp=dict(hidden=[128,128,128],alpha=1e-4,lr=1e-3,activation='tanh',batch=64),n=5,note='three layers of 128 tanh neurons'),
     'light10':dict(hp=None,n=5,note='10 TPE trials (the reference configuration and nine sampled)'),
     'tuned_single':dict(hp=SJ[mode]['hp'],n=1,note='tuned configuration, one network instead of a five-member ensemble')}
def cvscore(hp,XX,YY,G):
    from joblib import Parallel,delayed
    from surrogate import _fold
    folds=list(GroupKFold(3).split(XX,groups=G));return float(np.mean(Parallel(n_jobs=2)(delayed(_fold)(hp,XX,YY,a,b) for a,b in folds)))
def search(a):
    c,sc,y,seed,lab=a
    r=minimize(O.P((c,sc,y)),NSGA2(pop_size=120),('n_gen',100),seed=seed,verbose=False);i=O.select(r.F);x=r.X[i]
    return (c,f'{lab}|{seed}',x.tolist(),O.decode(x[None]).iloc[0].to_dict(),sc,y)
if __name__=='__main__':
    import pickle
    df=pd.read_csv(S+'/work/doe.csv');test=set(json.load(open(S+'/work/test_ids.json')));info={};MOD={};PK=S+'/work/models_defaults.pkl'
    if os.path.exists(PK): MOD,info=pickle.load(open(PK,'rb'))
    for mode in ([] if MOD else ['mech','nv']):
        d=df[df['mode']==mode].reset_index(drop=True);tr=~d.idx.isin(test);te=~tr
        XX=X(d,O.CL);YY=Yt(d,mode);G=d.idx.values;tun=(tr&~((d.sc=='ssp585')&(d.year==2080))).values
        for lab,c in cfgs(mode).items():
            t=time.time();hp=c['hp']
            if hp is None: hp,_=tune(XX[tun],YY[tun],G[tun],n_trials=10,timeout=1800,seed=0)
            ens=[mk(**hp,seed=s).fit(XX[tr],YY[tr]) for s in range(c['n'])];MOD.setdefault(lab,{})[mode]=dict(ens=ens,hp=hp)
            P=Yi(np.mean([m.predict(XX[te]) for m in ens],0),mode);A=Yi(YY[te],mode)
            cv=cvscore({k:v for k,v in hp.items()},XX[tun],YY[tun],G[tun])
            o=dict(hp=hp,n_members=c['n'],note=c['note'],cv=cv,seconds=time.time()-t)
            if mode=='mech': o.update(cool_cvrmse=metr(A[:,0],P[:,0])['cvrmse'],ech_cvrmse=metr(A[:,3],P[:,3])['cvrmse'])
            else: o.update(dis_mae=metr(A[:,0],P[:,0])['mae'],dis_cvrmse=metr(A[:,0],P[:,0])['cvrmse'])
            info.setdefault(lab,{})[mode]=o;print(mode,lab,{k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items() if k!='note'},flush=True)
    json.dump(info,open(S+'/work/defaults_info.json','w'),indent=1,default=str);pickle.dump((MOD,info),open(PK,'wb'))
    # errors on the pooled near-optimal candidates of decision_fair.py (same metrics as erroran.py)
    from scipy.stats import kendalltau
    C=pd.read_csv(S+'/work/cand_fair.csv');Xc=np.array([json.loads(s) for s in C.x]);tt=C.discomfort.values;L=O.LIMIT;band=np.abs(tt-L)<=60;ER=[]
    GEN=dict(O.M)   # the tuned general ensemble (work/models.pkl), as a check against work/erroran.csv
    for lab in ['general']+list(MOD):
        O.M.clear();O.M.update(GEN if lab=='general' else MOD[lab]);pdis=np.zeros(len(C));pl=np.zeros(len(C));li=np.zeros(len(C))
        for (c,sc,y),g in C.groupby(['city','sc','year']):
            ix=g.index.values;a,b,e=O.pred(O.decode(Xc[ix]),(c,sc,int(y)));pl[ix]=a;pdis[ix]=b;li[ix]=e
        E,lc,ca=O.objectives(O.decode(Xc),pl,li);taus=[]
        for _,g in C.groupby(['city','sc','year']):
            ix=g.index.values
            if len(ix)>=5: taus.append([kendalltau(lc[ix],C.lcc.values[ix])[0],kendalltau(ca[ix],C.co2.values[ix])[0]])
        taus=np.nanmean(np.array(taus),0);e=pdis-tt;nv=(C.hvac=='nv').values
        ER.append(dict(model=lab,mae_nv=float(np.abs(e[nv]).mean()),mae_band=float(np.abs(e[band]).mean()),acc=float(((pdis<=L)==(tt<=L)).mean()),
                       false_feasible=int(((pdis<=L)&(tt>L)).sum()),false_infeasible=int(((pdis>L)&(tt<=L)).sum()),tau_lcc=float(taus[0]),tau_co2=float(taus[1]),
                       lcc_mape=float(np.abs(lc/C.lcc-1).mean()*100),co2_mape=float(np.abs(ca/C.co2-1).mean()*100)))
    pd.DataFrame(ER).to_csv(S+'/work/erroran_defaults.csv',index=False);print(pd.DataFrame(ER).round(3).to_string(),flush=True)
    SF=S+'/work/defaults_sel.json';sel=json.load(open(SF)) if os.path.exists(SF) else [];t=time.time()
    for lab in MOD:
        if any(s_[1].startswith(lab+'|') for s_ in sel): continue
        O.M.clear();O.M.update(MOD[lab])   # forked workers inherit these models
        with mp.get_context('fork').Pool(2) as P: sel+=P.map(search,[(c,sc,y,seed,lab) for c in ['CDMX','GDL','CUE','HMO'] for sc,y in CLS for seed in (1,2,3)],chunksize=3)
        json.dump(sel,open(SF,'w'));print(lab,'searches done',round(time.time()-t),'s',flush=True)
    with mp.Pool(2) as P: R=P.map(job,[tuple(s_) for s_ in sel],chunksize=2)
    T=tab(R).drop(columns='x');T[['model','seed']]=T.lab.str.split('|',expand=True);T.to_csv(S+'/work/decision_defaults.csv',index=False)
    T['br']=T.discomfort>O.LIMIT;print(T.groupby('model').agg(br=('br','sum'),n=('br','size'),worst=('discomfort','max'),lcc=('lcc','mean'),co2=('co2','mean')).round(1),flush=True)
    print('DONE')
