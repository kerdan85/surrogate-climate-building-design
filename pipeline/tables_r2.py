"""R2: LaTeX tables added in the second revision, written from the result files to work/tables_r2/*.tex.
Run after selection_r2.py, weather_doc.py, sat_recheck.py, nvheat_recheck.py and defaults_r2.py (tables whose inputs
are missing are skipped)."""
import os,json,numpy as np,pandas as pd
os.makedirs('work/tables_r2',exist_ok=True)
CITY={'CDMX':'Mexico City','GDL':'Guadalajara','CUE':'Cuernavaca','HMO':'Hermosillo'}
SCL={'current':'Base','ssp126':'SSP1-2.6','ssp245':'SSP2-4.5','ssp370':'SSP3-7.0','ssp585':'SSP5-8.5'}
CLIMS=['current_2022']+[f'{s}_{y}' for y in (2050,2080) for s in ('ssp126','ssp245','ssp370','ssp585')]
def lab(cl):
    s,y=cl.split('_');return 'Base' if s=='current' else f'{SCL[s]} {y}'
def num(v,d=1):
    s=f'{v:.{d}f}';return s.replace('-','$-$') if v<0 and float(s)!=0 else s.lstrip('-')
def save(name,s): open(f'work/tables_r2/{name}.tex','w').write(s);print('wrote',name)

# ---- Table B1: monthly temperature changes ----
D=pd.read_csv('work/epw/deltas.csv');C=pd.read_csv('work/epw/cmip6_stats.csv')
rows=[]
for city,reg,name in (('CDMX',None,'Mexico City (site, Future Weather Generator)'),('GDL','NCA','Guadalajara and Hermosillo (NCA)'),('CUE','SCA','Cuernavaca (SCA)')):
    rows.append(r'\multicolumn{16}{l}{\textit{'+name+r'}}\\')
    for y in (2050,2080):
        for s in ('ssp126','ssp245','ssp370','ssp585'):
            d=D[(D.city==city)&(D.sc==s)&(D.year==y)].iloc[0];m=[d[f'm{i}'] for i in range(1,13)]
            if reg: c=C[(C.region==reg)&(C.sc==s)&(C.year==y)].iloc[0];extra=f"{int(c.n)} & {c.ann_p17:.1f}--{c.ann_p83:.1f}"
            else: extra='-- & --'
            rows.append(f"{SCL[s]} {y} & "+' & '.join(num(v) for v in m)+f" & {d.dT:.1f} & {extra}"+r'\\')
save('tab_monthly',r"""\begin{specialtable}[H]
\widetable
\caption{Monthly change in dry-bulb temperature applied to the base weather files ($^\circ$C). Mexico City: changes for the site obtained with the Future Weather Generator \cite{barceinas2024life,rodrigues2023future}. Guadalajara and Hermosillo (North Central America, NCA) and Cuernavaca (South Central America, SCA): CMIP6 multi-model median of the regional land-mean change from the IPCC WGI Atlas \cite{iturbide2020update,iturbide2022implementation}, 2041--2060 (2050) and 2071--2090 (2080) relative to 2005--2020. $n$ is the number of models; the last column is the 17th--83rd percentile range of the models' annual mean change.\label{tab:monthly}}
\footnotesize\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{lccccccccccccccc}
\toprule
Scenario & Jan & Feb & Mar & Apr & May & Jun & Jul & Aug & Sep & Oct & Nov & Dec & Annual & $n$ & Range\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")

# ---- Table B2: heat statistics of the weather files ----
Wst=pd.read_csv('work/epw/weather_stats.csv');rows=[]
order=[('base','current',2022,'Base')]+[('shift',s,y,f'{SCL[s]} {y}') for y in (2050,2080) for s in ('ssp126','ssp245','ssp370','ssp585')]+\
      [(k,s,2080,f'{n}, {SCL[s]} 2080') for k,n in (('stretch','Stretched'),('uhi','Heat island')) for s in ('ssp245','ssp585')]
for k,s,y,l in order:
    v=[]
    for c in CITY:
        r=Wst[(Wst.city==c)&(Wst.file==k)&(Wst.sc==s)&(Wst.year==y)].iloc[0];v+= [str(int(r.h30)),str(int(r.hot_days)),str(int(r.max_spell))]
    if k=='shift' and s=='ssp126' and y==2050: rows.append(r'\multicolumn{13}{l}{\textit{Delta-shift files}}\\')
    if k=='stretch' and s=='ssp245': rows.append(r'\multicolumn{13}{l}{\textit{Alternative files}}\\')
    rows.append(l+' & '+' & '.join(v)+r'\\')
thr=' / '.join(f"{CITY[c]} {Wst[Wst.city==c].hot_day_threshold.iloc[0]:.1f}" for c in CITY)
save('tab_wstats',r"""\begin{specialtable}[H]
\widetable
\caption{Heat statistics of the weather files: hours above 30~$^\circ$C (h), hot days (days whose maximum exceeds the 95th percentile of daily maxima in the city's base file: """+thr+r"""~$^\circ$C) and the longest run of consecutive hot days (spell, days).\label{tab:wstats}}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccccccccc}
\toprule
 & \multicolumn{3}{c}{Mexico City} & \multicolumn{3}{c}{Guadalajara} & \multicolumn{3}{c}{Cuernavaca} & \multicolumn{3}{c}{Hermosillo}\\
File & h & Days & Spell & h & Days & Spell & h & Days & Spell & h & Days & Spell\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")

# ---- Table A2: per-case gains and surrogate-EnergyPlus agreement ----
R=pd.read_csv('work/percase_r2.csv');rows=[]
for c in CITY:
    rows.append(r'\multicolumn{11}{l}{\textit{'+CITY[c]+r'}}\\')
    for cl in CLIMS:
        r=R[(R.city==c)&(R.clim==cl)].iloc[0]
        pk='=' if r.sur_pick_same else (num(r.sur_dlcc,2)+' / '+num(r.sur_dco2,2)+('' if r.sur_pick_ok else r'$^{*}$'))
        rows.append(f"{lab(cl)} & {int(r.n_ok)} & {r.acc*100:.0f} & {r.tau_lcc:.2f} & {r.tau_co2:.2f} & {pk} & {num(r.sobol_dl,2)} & {num(r.sobol_dc,2)} & {num(r.all_dl,2)} & {num(r.all_dc,2)} & {'Yes' if r.all_dominated>0 else 'No'}"+r'\\')
save('tab_percase',r"""\begin{specialtable}[H]
\widetable
\caption{Case-level results of verification and design gain. Compliant: candidates (of 15) meeting the limit in EnergyPlus; Correct: share of the 15 correctly classified against the limit by the surrogate; $\tau$: Kendall's rank correlation between surrogate and EnergyPlus life-cycle cost and carbon over the 15 candidates; Surrogate pick: ``='' if the candidate the surrogate would have chosen is the verified selection, otherwise its difference in cost / carbon (\%) from the verified selection ($^{*}$ breaches the limit in EnergyPlus); $\Delta$: difference in cost and carbon (\%) of the verified selection from the best compliant design among the 128 Sobol samples and among all 200 samples, chosen by the same rule; Dom.: dominated by a compliant sample.\label{tab:percase}}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccccc}
\toprule
 & & Correct & \multicolumn{2}{c}{$\tau$} & Surrogate pick & \multicolumn{2}{c}{$\Delta$ vs Sobol (\%)} & \multicolumn{2}{c}{$\Delta$ vs all (\%)} & \\
Climate & Compliant & (\%) & Cost & Carbon & cost / carbon (\%) & Cost & Carbon & Cost & Carbon & Dom.\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")

# ---- Table: selection weights ----
W=pd.read_csv('work/selection_weights.csv');rows=[]
for w,d in W.groupby('w'):
    nm={0:'0 (carbon only)',0.5:'0.5 (base case)',1:'1 (cost only)'}.get(w,str(w))
    rng=lambda s:f"{num(s.mean(),2)} [{num(s.min(),2)}, {num(s.max(),2)}]"
    rows.append(f"{nm} & {int(d.changed.sum())} & {rng(d.dlcc)} & {rng(d.dco2)} & {int(d.hvac_changed.sum())}"+r'\\')
save('tab_weights',r"""\begin{specialtable}[H]
\tablesize{\footnotesize}
\caption{Effect of the cost weight $w$ in the utopia-point distance on the 36 verified selections: selections that change, change in life-cycle cost and carbon from the base-case selection (\%, mean [min, max]) and selections whose cooling mode changes.\label{tab:weights}}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
$w$ & Changed & $\Delta$LCC (\%) & $\Delta$carbon (\%) & Mode\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")

# ---- Tables 8 and 9: surrogate comparison (accuracy; near-optimal candidates), with the configurations of defaults_r2.py ----
LAB={'general':'Tuned general MLP','city':'Tuned city MLPs','gp':'Gaussian process','xgb':'XGBoost','reference':'Untuned general MLP (2$\\times$64 ReLU)',
     'rf':'Random forest','quadratic':'Quadratic','linear':'Linear','sk_default':'Untuned, scikit-learn default (1$\\times$100 ReLU)','small_relu':'Untuned, 2$\\times$32 ReLU',
     'deep_tanh':'Untuned, 3$\\times$128 tanh','light10':'Lightly tuned (10 trials)','tuned_single':'Tuned, single network'}
NEW=['sk_default','small_relu','deep_tanh','light10','tuned_single']
if os.path.exists('work/defaults_info.json') and os.path.exists('work/erroran_defaults.csv'):
    cf=pd.read_csv('work/compare_fair.csv');fi=json.load(open('work/fair_info.json'));di=json.load(open('work/defaults_info.json'))
    cv=lambda m,o,t:cf[(cf.model==m)&(cf['mode']=='mech')&(cf.output==o)&(cf.test==t)].cv.iloc[0]
    ma=lambda m,t:cf[(cf.model==m)&(cf['mode']=='nv')&(cf.output=='discomfort')&(cf.test==t)].mae.iloc[0]
    tun={'general':fi['mech']['general']['s']+fi['nv']['general']['s'],'xgb':fi['mech']['xgb']['s']+fi['nv']['xgb']['s'],'gp':fi['mech']['gp']['s']+fi['nv']['gp']['s'],
         'city':sum(v['s'] for md in ('mech','nv') for v in fi[md]['city'].values())}
    rows=[]
    for m in ['general','city','gp','xgb','reference','rf','quadratic','linear']:
        rows.append(f"{LAB[m]} & {cv(m,'cool_load','unseen'):.1f} & {cv(m,'cool_load','hottest'):.1f} & {cv(m,'E_ch','unseen'):.1f} & {ma(m,'unseen'):.0f} & {ma(m,'hottest'):.0f} & "+(f"{tun[m]:.0f}" if m in tun else '--')+r'\\')
    rows.append(r'\midrule')
    for m in NEW:
        a,b=di[m]['mech'],di[m]['nv'];rows.append(f"{LAB[m]} & {a['cool_cvrmse']:.1f} & -- & {a['ech_cvrmse']:.1f} & {b['dis_mae']:.0f} & -- & "+(f"{a['seconds']+b['seconds']:.0f}" if m=='light10' else '--')+r'\\')
    save('tab_compare',r"""\begin{specialtable}[H]
\widetable
\caption{Surrogate accuracy with equal tuning effort. Cooling and chiller-plant electricity are CVRMSE (\%) for mechanical designs; NV thermal discomfort is the mean absolute error (h) for naturally ventilated designs. ``Unseen'' is the 30 test designs and ``hottest'' the SSP5-8.5 2080 hold-out. Tuning time is the total for both modes in seconds on two cores. The models below the line are the additional configurations of the decision-level test, trained on all training designs and tested on the unseen designs only.\label{tab:compare}}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Mechanical CVRMSE (\%)} & \multicolumn{2}{c}{NV MAE (h)} & \\
Model & Cooling & Cooling, hottest & Chiller plant & Unseen & Hottest & Tuning (s)\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")
    E0=pd.read_csv('work/erroran.csv').set_index('model');E1=pd.read_csv('work/erroran_defaults.csv').set_index('model');rows=[]
    for m in ['general','city','gp','xgb','reference']+NEW:
        r=E0.loc[m] if m in E0.index else E1.loc[m]
        rows.append(f"{LAB[m]} & {r.mae_nv:.0f} & {r.mae_band:.0f} & {int(r.false_feasible)} & {int(r.false_infeasible)} & {r.tau_lcc:.2f} & {r.tau_co2:.2f} & {r.lcc_mape:.2f} & {r.co2_mape:.2f}"+r'\\')
        if m=='reference': rows.append(r'\midrule')
    save('tab_nearopt',r"""\begin{specialtable}[H]
\widetable
\caption{Errors on the pool of 2700 near-optimal candidates proposed by the five surrogates of the decision-level test and simulated in EnergyPlus (694 naturally ventilated). ``Near limit'' is within 60~h of 195~h; false feasible and false infeasible are misclassifications against the limit; $\tau$ is Kendall's rank correlation within each case; cost and carbon errors are mean absolute percentage errors. The configurations below the line are evaluated on the same pool.\label{tab:nearopt}}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{NV MAE (h)} & False & False & \multicolumn{2}{c}{$\tau$} & \multicolumn{2}{c}{Error (\%)}\\
Model & All & Near limit & feasible & infeasible & Cost & Carbon & Cost & Carbon\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")
    print('general check:',E1.loc['general'][['mae_nv','mae_band','false_feasible','false_infeasible']].to_dict(),'vs',E0.loc['general'][['mae_nv','mae_band','false_feasible','false_infeasible']].to_dict())

# ---- Table 10: decision-level test, extended ----
if os.path.exists('work/decision_defaults.csv') and os.path.exists('work/decision_stats_r2.json'):
    T=pd.concat([pd.read_csv('work/decision_fair.csv'),pd.read_csv('work/decision_defaults.csv')],ignore_index=True);T['br']=T.discomfort>195
    st={**json.load(open('work/decision_stats.json')),**json.load(open('work/decision_stats_r2.json'))};rows=[]
    for m in ['general','city','gp','xgb','reference']+NEW:
        g=T[T.model==m];bs=' / '.join(str(int(g[g.seed==s].br.sum())) for s in (1,2,3));ex=float((g.discomfort-195).clip(lower=0).sum())
        if m=='general': tail='-- & -- & --'
        else:
            q=st[m];tail=f"{q['p_mcnemar']:.2f} & {num(q['d_lcc_pct'],2)} [{num(q['d_lcc_ci'][0],2)}, {num(q['d_lcc_ci'][1],2)}] & {num(q['d_co2_pct'],2)} [{num(q['d_co2_ci'][0],2)}, {num(q['d_co2_ci'][1],2)}]"
        rows.append(f"{LAB[m]} & {bs} & {int(g.br.sum())} & {ex:.0f} & {g.discomfort.max():.0f} & {tail}"+r'\\')
        if m=='reference': rows.append(r'\midrule')
    save('tab_decision',r"""\begin{specialtable}[H]
\widetable
\caption{Decision-level test: surrogate-only selections simulated in EnergyPlus (36 cases, three seeds). Exceedance is the total of hours above 195~h. The last three columns compare each surrogate with the tuned general network on the same case and seed: exact McNemar $p$ for the paired breaches, and mean difference in life-cycle cost and carbon (\%) with 95\% bootstrap intervals over the 36 cases. The models below the line are the additional configurations used to test the sensitivity of the comparison to the untuned baseline.\label{tab:decision}}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccc}
\toprule
 & Breaches by seed & Total & Exceedance & Worst & McNemar & & \\
Surrogate & (of 36) & (of 108) & (h) & (h) & $p$ & $\Delta$LCC (\%) & $\Delta$carbon (\%)\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")

# ---- Saturday occupancy and zone-level comfort ----
if os.path.exists('work/sat_recheck.csv') and os.path.exists('work/nvheat_recheck.csv'):
    d=pd.read_csv('work/sat_recheck.csv');h=pd.read_csv('work/nvheat_recheck.csv');ZN=['PB1','PB2','P1','P2','P3','P4']
    mm=lambda s,k=0:f"{s.median():.{k}f} [{s.max():.{k}f}]"
    ms=d[(d.hvac!='nv')&(d.variant=='sat')];mb=d[(d.hvac!='nv')&(d.variant=='base')]
    nb=d[(d.hvac=='nv')&(d.variant=='base')];ns=d[(d.hvac=='nv')&(d.variant=='sat')];hh=h[h.variant=='heat'];h0=h[h.variant=='noheat']
    L2=0.05*ns.occ_all.iloc[0]
    rows=[f"Mechanical, all cities & {len(mb)//9} $\\times$ 9 & {mm(mb.hrs_wd)} & {int((mb.hrs_wd>195).sum())} & {mm(ms.hrs_all)} & {int((ms.hrs_all>L2).sum())} & {mm(mb.zone_max)} & {int((mb.zone_max>195).sum())} & {mm(mb.dh_wd)} & {mb.spell_wd_max.max():.0f}"+r'\\',
          f"Mexico City, natural ventilation & {len(nb)//9} $\\times$ 9 & {mm(nb.hrs_wd)} & {int((nb.hrs_wd>195).sum())} & {mm(ns.hrs_all)} & {int((ns.hrs_all>L2).sum())} & {mm(nb.zone_max)} & {int((nb.zone_max>195).sum())} & {mm(nb.dh_wd)} & {nb.spell_wd_max.max():.0f}"+r'\\',
          f"\\quad with heating & {len(hh)//9} $\\times$ 9 & {mm(hh.hrs_mm)} & {int((hh.hrs_mm>195).sum())} & -- & -- & {mm(hh.worst_zone_mm)} & {int((hh.worst_zone_mm>195).sum())} & {mm(hh.dh_mm)} & {hh.spell_mm_max.max():.0f}"+r'\\']
    save('tab_satcheck',r"""\begin{specialtable}[H]
\widetable
\caption{Thermal discomfort of the as-built, selected and robust designs in all nine climates of their city (design--climate pairs), as median [maximum] over the pairs and number of pairs above the limit (Over). Weekdays: area-weighted hours over the 3900 weekday occupied hours (limit 195~h). With Saturdays: over 4212 hours, with the library open on Saturdays 08:00--14:00 at 5\% occupancy (limit 5\%, 211~h). Worst zone: hours of the zone with most hours (limit 195~h). Degree-hours: area-weighted sum of the exceedance of the band over weekday occupied hours (K$\cdot$h). Longest run: consecutive occupied hours outside the band in any zone. ``With heating'' adds heating to 20~$^\circ$C in occupied hours to the naturally ventilated designs; its cold side is judged against the 20~$^\circ$C heating setpoint and its warm side against the adaptive upper limit.\label{tab:satcheck}}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccccc}
\toprule
 & & \multicolumn{2}{c}{Weekdays (h)} & \multicolumn{2}{c}{With Saturdays (h)} & \multicolumn{2}{c}{Worst zone (h)} & Degree-hours & Longest\\
Designs & Pairs & Median [max] & Over & Median [max] & Over & Median [max] & Over & (K$\cdot$h) & run (h)\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")
    rows=[]
    for lab_,q,ck,ca in (('Without heating',h0,'cold_','hrs_cold'),('With heating',hh,'coldmm_','hrs_cold_mm')):
        rows.append(f"{lab_} & Too cold & "+' & '.join(mm(q[ck+z]) for z in ZN)+f" & {mm(q[ca])}"+r'\\')
        rows.append(" & Too warm & "+' & '.join(mm(q['hot_'+z]) for z in ZN)+f" & {mm(q['hrs_hot'])}"+r'\\')
    ar=dict(PB1=352,PB2=432,P1=2495,P2=2111,P3=2515,P4=2126)
    save('tab_zones',r"""\begin{specialtable}[H]
\widetable
\caption{Weekday occupied hours outside the adaptive band by zone for the ten naturally ventilated Mexico City designs (nine selected and the robust design) in the nine climates, as median [maximum] over the 90 design--climate pairs, without heating (adaptive band) and with heating to 20~$^\circ$C in occupied hours (cold side judged against the heating setpoint, warm side against the adaptive upper limit). PB1 and PB2 are the two ground-floor zones and P1--P4 the upper storeys; floor areas are in m$^2$.\label{tab:zones}}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccccccc}
\toprule
 & & PB1 & PB2 & P1 & P2 & P3 & P4 & Area-\\
 & & ("""+str(ar['PB1'])+r""") & ("""+str(ar['PB2'])+r""") & ("""+str(ar['P1'])+r""") & ("""+str(ar['P2'])+r""") & ("""+str(ar['P3'])+r""") & ("""+str(ar['P4'])+r""") & weighted\\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{specialtable}
""")
    chk=nb.set_index(['design','sc','year']).hrs_wd.sub(h0.set_index(['design','sc','year']).hrs).abs().max()
    print('check: sat_recheck base vs nvheat noheat, max abs diff in area-weighted hours',chk)
