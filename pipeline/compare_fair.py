"""R1 test-error comparison of the equal-effort surrogates (plus simple baselines) on unseen designs and with the hottest
scenario held out. Near-optimal candidate errors are in erroran.py."""
import sys,json,pickle,time;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor as RF
from surrogate import X,Yt,Yi,mk,S
from fair_compare import xgb,fit_gp_fixed,REF,CITIES
from sklearn.gaussian_process.kernels import *  # noqa: for kernel repr
df=pd.read_csv(S+'/work/doe.csv');cl=pickle.load(open(S+'/work/clim.pkl','rb'));tid=set(json.load(open(S+'/work/test_ids.json')));F=pickle.load(open(S+'/work/models_fair.pkl','rb'));M=pickle.load(open(S+'/work/models.pkl','rb'));INFO=json.load(open(S+'/work/fair_info.json'))
rows=[]
for mode in ['mech','nv']:
    d=df[df['mode']==mode].reset_index(drop=True);te=d.idx.isin(tid).values;tr=~te;hot=((d.sc=='ssp585')&(d.year==2080)).values;XX=X(d,cl);YY=Yt(d,mode);A=Yi(YY,mode)
    outs=['cool_load','discomfort','E_ch','E_gs'] if mode=='mech' else ['discomfort','disc_hot'];cols=[0,1,3,4] if mode=='mech' else [0,1]
    def predict(ms,Xq): return np.mean([m.predict(Xq) for m in ms],0)
    builders={'general':lambda a:[mk(**M[mode]['hp'],seed=s).fit(XX[a],YY[a]) for s in range(5)],'reference':lambda a:[mk(**REF,seed=s).fit(XX[a],YY[a]) for s in range(5)],
              'xgb':lambda a:[xgb(INFO[mode]['xgb']['hp']).fit(XX[a],YY[a])],'gp':lambda a:[fit_gp_fixed(F[mode]['gp']['ens'][0].regressor_[-1].kernel_,XX[a],YY[a])],
              'linear':lambda a:[make_pipeline(StandardScaler(),LinearRegression()).fit(XX[a],YY[a])],'quadratic':lambda a:[make_pipeline(StandardScaler(),PolynomialFeatures(2),LinearRegression()).fit(XX[a],YY[a])],
              'rf':lambda a:[make_pipeline(StandardScaler(),RF(300,min_samples_leaf=2,random_state=0,n_jobs=2)).fit(XX[a],YY[a])]}
    for lab,b in list(builders.items())+[('city',None)]:
        P=np.zeros_like(YY);PH=np.zeros_like(YY);t=time.time()
        if lab=='city':
            for c in CITIES:
                k=(d.city==c).values;hp=INFO[mode]['city'][c]['hp']
                P[te&k]=predict(F[mode]['city_'+c]['ens'],XX[te&k]);PH[te&hot&k]=predict([mk(**hp,seed=0).fit(XX[tr&~hot&k],YY[tr&~hot&k])],XX[te&hot&k])
        else:
            P[te]=predict(b(tr),XX[te]);PH[te&hot]=predict(b(tr&~hot)[:1],XX[te&hot])
        ft=time.time()-t;Q=Yi(P,mode);QH=Yi(PH,mode)
        for j,o in zip(cols,outs):
            for test,mask,QQ in (('unseen',te,Q),('hottest',te&hot,QH)):
                e=QQ[mask,j]-A[mask,j];rows.append(dict(mode=mode,model=lab,output=o,test=test,cv=float(np.sqrt((e**2).mean())/A[mask,j].mean()*100),mae=float(np.abs(e).mean()),bias=float(e.mean()),r2=float(1-(e**2).sum()/((A[mask,j]-A[mask,j].mean())**2).sum()),fit_s=ft))
        print(mode,lab,round(ft),flush=True)
R=pd.DataFrame(rows);R.to_csv(S+'/work/compare_fair.csv',index=False);print(R.pivot_table(index=['mode','output','test'],columns='model',values='cv').round(1).to_string())
