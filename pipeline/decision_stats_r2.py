"""R2: paired tests of the additional network configurations of defaults_r2.py against the tuned general network,
as in decision_stats.py (exact McNemar test on paired breaches of the 195 h limit; bootstrap over the 36 city-climate
cases, 5000 resamples, seed 0). Vectorised version of the same statistics. Writes work/decision_stats_r2.json."""
import json,numpy as np,pandas as pd
from scipy.stats import binomtest
A=pd.read_csv('work/decision_fair.csv');B=pd.read_csv('work/decision_defaults.csv')
T=pd.concat([A[A.model=='general'],B],ignore_index=True);T['br']=T.discomfort>195;T['case']=T.city+'_'+T.sc+'_'+T.year.astype(str)
piv=lambda v:T.pivot_table(index=['case','seed'],columns='model',values=v,aggfunc='first')
W=piv('br').astype(bool);L=piv('lcc');G=piv('co2')
cases=W.index.get_level_values(0).unique();seeds=sorted(W.index.get_level_values(1).unique())
arr=lambda D,m:np.array([[D.loc[(c,s),m] for s in seeds] for c in cases],dtype=float)   # cases x seeds
rng=np.random.default_rng(0);out={}
for m in [c for c in W.columns if c!='general']:
    b=int((W.general&~W[m]).sum());c=int((~W.general&W[m]).sum());p=binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.0
    wg,wm=arr(W,'general'),arr(W,m);rl=arr(L,m)/arr(L,'general')-1;rg=arr(G,m)/arr(G,'general')-1
    K=rng.choice(len(cases),(5000,len(cases)))
    bs=np.c_[wm[K].mean((1,2))-wg[K].mean((1,2)),rl[K].mean((1,2))*100,rg[K].mean((1,2))*100]
    out[m]=dict(general_only=b,other_only=c,p_mcnemar=p,breach_general=int(W.general.sum()),breach_other=int(W[m].sum()),
        d_breach_ci=np.percentile(bs[:,0],[2.5,97.5]).tolist(),d_lcc_pct=float(rl.mean()*100),d_lcc_ci=np.percentile(bs[:,1],[2.5,97.5]).tolist(),
        d_co2_pct=float(rg.mean()*100),d_co2_ci=np.percentile(bs[:,2],[2.5,97.5]).tolist())
    print(m,{k:(round(v,3) if isinstance(v,float) else v) for k,v in out[m].items()},flush=True)
json.dump(out,open('work/decision_stats_r2.json','w'),indent=1)
