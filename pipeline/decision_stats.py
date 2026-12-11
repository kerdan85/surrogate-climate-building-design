"""R1: paired tests on the decision-level comparison (decision_fair.csv). Exact McNemar test on paired breaches of the
195 h limit, and a bootstrap over the 36 city-climate cases for the difference in breach rate and in mean cost/carbon."""
import json,numpy as np,pandas as pd
from scipy.stats import binomtest
S='.';T=pd.read_csv(S+'/work/decision_fair.csv');T['br']=T.discomfort>195;T['case']=T.city+'_'+T.sc+'_'+T.year.astype(str)
W=T.pivot_table(index=['case','seed'],columns='model',values='br',aggfunc='first').astype(bool)
L=T.pivot_table(index=['case','seed'],columns='model',values='lcc',aggfunc='first');G=T.pivot_table(index=['case','seed'],columns='model',values='co2',aggfunc='first')
rng=np.random.default_rng(0);cases=W.index.get_level_values(0).unique();out={}
for m in [c for c in W.columns if c!='general']:
    b=int((W.general&~W[m]).sum());c=int((~W.general&W[m]).sum());p=binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.0
    bs=[]
    for _ in range(5000):
        k=rng.choice(cases,len(cases));q=pd.concat([W.loc[i] for i in k]);ql=pd.concat([L.loc[i] for i in k]);qg=pd.concat([G.loc[i] for i in k])
        bs.append([q[m].mean()-q.general.mean(),(ql[m]/ql.general-1).mean()*100,(qg[m]/qg.general-1).mean()*100])
    bs=np.array(bs);out[m]=dict(general_only=b,other_only=c,p_mcnemar=p,breach_general=int(W.general.sum()),breach_other=int(W[m].sum()),
        d_breach_ci=np.percentile(bs[:,0],[2.5,97.5]).tolist(),d_lcc_pct=float((L[m]/L.general-1).mean()*100),d_lcc_ci=np.percentile(bs[:,1],[2.5,97.5]).tolist(),
        d_co2_pct=float((G[m]/G.general-1).mean()*100),d_co2_ci=np.percentile(bs[:,2],[2.5,97.5]).tolist())
    print(m,out[m],flush=True)
json.dump(out,open(S+'/work/decision_stats.json','w'),indent=1)
