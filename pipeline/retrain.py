"""Rebuilds work/models.pkl and work/clim.pkl without repeating the hyperparameter search: the ensemble of five networks is
trained with the hyperparameters stored in work/surrogate.json on the same training designs (work/test_ids.json), as in
surrogate.py. Prints the test-set metrics next to the stored ones, as a check that the rebuilt models are the same."""
import sys,json,pickle,os;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from surrogate import climate_table,X,Yt,Yi,mk,metr,S
if __name__=='__main__':
    df=pd.read_csv(S+'/work/doe.csv');cl=climate_table();pickle.dump(cl,open(S+'/work/clim.pkl','wb'))
    SJ=json.load(open(S+'/work/surrogate.json'));test=set(json.load(open(S+'/work/test_ids.json')));models={}
    for mode in ['mech','nv']:
        d=df[df['mode']==mode].reset_index(drop=True);tr=~d.idx.isin(test);te=~tr
        XX=X(d,cl);YY=Yt(d,mode);g=SJ[mode]['hp']
        ens=[mk(**g,seed=s).fit(XX[tr],YY[tr]) for s in range(5)];models[mode]=dict(ens=ens,hp=g)
        P=Yi(np.mean([m.predict(XX[te]) for m in ens],0),mode);A=Yi(YY[te],mode)
        names=['cool_load','discomfort','light','E_ch','E_gs','E_fan'] if mode=='mech' else ['discomfort','disc_hot','light']
        for i,n in enumerate(names):
            new=metr(A[:,i],P[:,i]);old=SJ[mode]['hold_out'][n]
            print(mode,n,'MAE new %.6g stored %.6g'%(new['mae'],old['mae']),'CVRMSE new',None if new['cvrmse'] is None else round(new['cvrmse'],4),'stored',None if old.get('cvrmse') is None else round(old['cvrmse'],4),flush=True)
    pickle.dump(models,open(S+'/work/models.pkl','wb'));print('saved models.pkl')
