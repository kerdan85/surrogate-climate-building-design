"""Graphical abstract: climate map -> tuned surrogate -> results (drawn from project data)."""
import sys,json,pickle;sys.path.insert(0,'pipeline')
import numpy as np,pandas as pd,pyreadr,warnings;warnings.filterwarnings('ignore')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,PathPatch;from matplotlib.path import Path
from shapely.geometry import shape,Point
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555555','xtick.color':'#333333','ytick.color':'#333333','axes.titlesize':10,'axes.titleweight':'bold','axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.frameon':False,'pdf.fonttype':42})
grid=dict(color='#e3e3e3',lw=.6)
fig=plt.figure(figsize=(12,6),dpi=200);fig.patch.set_facecolor('white')
fig.text(0.5,0.965,'Hyperparameter-tuned surrogate models for climate-responsive building design under future climate scenarios',ha='center',va='top',fontsize=14,fontweight='bold')
def head(x,t): fig.text(x,0.885,t,ha='center',va='top',fontsize=11.5,fontweight='bold')
def arrow(x0,x1,y=0.5): fig.add_artist(FancyArrowPatch((x0,y),(x1,y),transform=fig.transFigure,arrowstyle='simple,head_width=1.1,head_length=1.0,tail_width=0.45',mutation_scale=14,fc='#444444',ec='none'))
# ---------- climate map
head(0.17,'Four climates, present to 2080')
d=pyreadr.read_r('mapdata/climatezones.rda')['climatezones'];d['Cls']=d.Cls.astype(str)
G=json.load(open('mapdata/ne_50m_admin_0_countries.geojson'))
M=[shape(f['geometry']) for f in G['features'] if f['properties']['ADM0_A3']=='MEX'][0]
others=[shape(f['geometry']) for f in G['features'] if f['properties']['ADM0_A3'] in('USA','GTM','BLZ','HND','SLV','CUB')]
q=d[(d.Lat>13)&(d.Lat<33.5)&(d.Lon>-119)&(d.Lon<-85)].copy();q=q[[M.buffer(.25).contains(Point(a,b)) for a,b in zip(q.Lon,q.Lat)]]
CM=dict(Af='#0b5fa5',Am='#2a78d6',Aw='#86b6ef',As='#b7d3f6',BWh='#c9462c',BWk='#eb8f6a',BSh='#eda100',BSk='#f5cf73',Cwa='#1baf7a',Cwb='#7fd1ae',Cfa='#008300',Cfb='#6fb86f',Csa='#c9d64f',Csb='#e4eb9a')
ax=fig.add_axes([0.01,0.30,0.32,0.55])
for g in others:
    for p in (g.geoms if g.geom_type=='MultiPolygon' else [g]): ax.fill(*p.exterior.xy,fc='#f2f2f2',ec='#cccccc',lw=.4)
verts=[];codes=[]
for p in (list(M.geoms) if M.geom_type=='MultiPolygon' else [M]):
    a=np.array(p.exterior.coords);verts+=a.tolist();codes+=[Path.MOVETO]+[Path.LINETO]*(len(a)-2)+[Path.CLOSEPOLY]
clip=PathPatch(Path(verts,codes),transform=ax.transData,fc='none',ec='#333333',lw=.7);ax.add_patch(clip)
for c,g in q.groupby('Cls'):
    col=CM.get(c,'#bbbbbb')
    for a,b in zip(g.Lon,g.Lat):
        r=ax.add_patch(plt.Rectangle((a-.25,b-.25),.5,.5,fc=col,ec=col,lw=.1));r.set_clip_path(clip)
mc=json.load(open('work/map_cities.json'))
off={'Hermosillo':(-1.0,1.9),'Guadalajara':(-5.0,-2.6),'Mexico City':(2.2,3.6),'Cuernavaca':(2.6,-3.6)}
for n,(la,lo,k) in mc.items():
    ax.plot(lo,la,'o',ms=6.5,mfc='white',mec='black',mew=1.3,zorder=5);dx,dy=off[n]
    ax.annotate(f'{n} ({k})',(lo,la),(lo+dx,la+dy),fontsize=8.5,ha='center',arrowprops=dict(arrowstyle='-',lw=.7,color='black'),zorder=6,bbox=dict(fc='white',ec='#888888',lw=.5,boxstyle='square,pad=.25'))
ax.set_xlim(-118.5,-86);ax.set_ylim(13.5,33.5);ax.set_aspect(1.05);ax.axis('off')
fig.text(0.17,0.255,'Köppen-Geiger climates; future weather morphed\nwith CMIP6 deltas for SSP1-2.6 to SSP5-8.5,\n2050 and 2080 (36 climate cases)',ha='center',va='top',fontsize=9,linespacing=1.35)
fig.text(0.17,0.135,'EnergyPlus library model (7200 runs)\n→ tuned neural-network surrogate\n→ NSGA-II design search',ha='center',va='top',fontsize=9,fontweight='bold',linespacing=1.35)
arrow(0.335,0.365)
# ---------- future weather matrices
head(0.52,'Future weather and as-built response')
R=json.load(open('work/results.json'));D=pd.DataFrame(R['deltas'])
CI=['HMO','GDL','CDMX','CUE'];NM=dict(CDMX='Mexico City',GDL='Guadalajara',CUE='Cuernavaca',HMO='Hermosillo')
SC=['ssp126','ssp245','ssp370','ssp585'];COLS=[(s,y) for y in (2050,2080) for s in SC]
XL=[f"{s[3]}-{s[4]}.{s[5]}" for s,y in COLS]
def mat(rect,V,cmap,fmt,title,cb):
    ax=fig.add_axes(rect);im=ax.imshow(V,cmap=cmap,aspect='auto',vmin=0,vmax=V.max()*1.08)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            r,g,b_,_=im.cmap(im.norm(V[i,j]));ax.text(j,i,fmt.format(V[i,j]),ha='center',va='center',fontsize=8,color='white' if (0.3*r+0.59*g+0.11*b_)<0.55 else 'black')
    ax.set_yticks(range(4),[NM[c] for c in CI]);ax.set_xticks(range(8),XL,fontsize=7.5);ax.tick_params(length=0)
    for k in ax.spines.values(): k.set_visible(False)
    ax.axvline(3.5,color='white',lw=3)
    ax.text(1.5,-0.75,'2050',ha='center',fontsize=8.5,fontweight='bold');ax.text(5.5,-0.75,'2080',ha='center',fontsize=8.5,fontweight='bold')
    ax.set_title(title,fontsize=9,fontweight='normal',pad=16);ax.set_xlabel('SSP scenario',fontsize=8.5)
V1=np.array([[D[(D.city==c)&(D.sc==s)&(D.year==y)].dT.iloc[0] for s,y in COLS] for c in CI])
V2=np.array([[R['asbuilt'][c][f'{s}_{y}']['dcool'] for s,y in COLS] for c in CI])
mat([0.445,0.535,0.215,0.235],V1,'YlOrRd','{:.1f}','Annual mean warming applied (°C)',True)
mat([0.445,0.135,0.215,0.235],V2,'Blues','{:.0f}','As-built cooling load increase (%)',True)
arrow(0.665,0.70)
# ---------- results
head(0.855,'Better designs that hold up in simulation')
x=pd.read_csv('work/cross_econ.csv');op=json.load(open('work/opt.json'))['res']
a3=fig.add_axes([0.745,0.47,0.235,0.34])
for k,col,lb in (('current_2022','#2a78d6','Present climate'),('ssp585_2080','#e0662f','SSP5-8.5, 2080')):
    Fm=np.array(op['CDMX']['pareto'][k]['F']);Fm=Fm[Fm[:,2]<=195];a3.scatter(Fm[:,0],Fm[:,1],s=8,color=col,alpha=.6,lw=0,label=lb)
g=x[(x.city=='CDMX')&(x.clim=='ssp585_2080')];ab=g[g.design=='asbuilt'].iloc[0];rb=g[g.design=='robust'].iloc[0]
a3.scatter(ab.lcc/1e6,ab.co2/1e6,marker='X',s=55,color='black',label='As-built design',zorder=3);a3.scatter(rb.lcc/1e6,rb.co2/1e6,marker='D',s=36,color='white',edgecolor='black',lw=1.2,label='Robust design',zorder=3)
a3.set_xlabel('Life-cycle cost (M USD)');a3.set_ylabel('Life-cycle carbon (kt CO$_2$e)');a3.grid(True,**grid);a3.set_axisbelow(True);a3.legend(fontsize=7.5,loc='center',bbox_to_anchor=(.42,.62),handletextpad=.2)
a3.set_title('Pareto fronts, Mexico City',fontsize=9,fontweight='normal')
a4=fig.add_axes([0.80,0.10,0.18,0.22])
ms=pd.read_csv('work/mc_summary.csv');CI2=['CDMX','GDL','CUE','HMO'];xx=np.arange(4)
for j,(col,lb,cl) in enumerate((('dlcc','Cost','#9fc3ef'),('dco2','Carbon','#2a78d6'))):
    q=[ms[(ms.city==c)&(ms.design=='robust')][col].values*-100 for c in CI2];med=[np.median(v) for v in q];lo=[np.percentile(v,5) for v in q];hi=[np.percentile(v,95) for v in q]
    a4.bar(xx+(j-.5)*.36,med,.34,color=cl,label=lb);a4.vlines(xx+(j-.5)*.36,lo,hi,color='black',lw=1)
a4.set_xticks(xx,['Mexico\nCity','Guada-\nlajara','Cuerna-\nvaca','Hermo-\nsillo'],fontsize=7.5);a4.set_ylabel('Saving vs as built (%)');a4.yaxis.grid(True,**grid);a4.set_axisbelow(True);a4.legend(fontsize=7.5,loc='upper right')
a4.set_title('Robust design savings, 2000 Monte Carlo\nsamples (median, 5th-95th percentile)',fontsize=9,fontweight='normal')
fig.savefig('figures/graphical_abstract.png',dpi=200,facecolor='white');fig.savefig('figures/graphical_abstract.pdf',facecolor='white')
