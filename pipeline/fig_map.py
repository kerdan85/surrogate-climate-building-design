"""Map of the four cities over Köppen-Geiger climate classes (0.5 degree; kgc R package data)."""
import json,numpy as np,pandas as pd,pyreadr,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely.geometry import shape,Point
from shapely.ops import unary_union
d=pyreadr.read_r('mapdata/climatezones.rda')['climatezones'];d['Cls']=d.Cls.astype(str)
G=json.load(open('mapdata/ne_50m_admin_0_countries.geojson'))
M=[shape(f['geometry']) for f in G['features'] if f['properties']['ADM0_A3']=='MEX'][0]
others=[shape(f['geometry']) for f in G['features'] if f['properties']['ADM0_A3'] in('USA','GTM','BLZ','HND','SLV','CUB')]
q=d[(d.Lat>13)&(d.Lat<33.5)&(d.Lon>-119)&(d.Lon<-85)].copy();q=q[[M.buffer(.25).contains(Point(a,b)) for a,b in zip(q.Lon,q.Lat)]]
print(q.Cls.value_counts().to_dict())
CC=[('Af','#0b5fa5'),('Am','#2a78d6'),('Aw','#86b6ef'),('As','#b7d3f6'),('BWh','#c9462c'),('BWk','#eb8f6a'),('BSh','#eda100'),('BSk','#f5cf73'),('Cwa','#1baf7a'),('Cwb','#7fd1ae'),('Cfa','#008300'),('Cfb','#6fb86f'),('Csa','#c9d64f'),('Csb','#e4eb9a')]
CM=dict(CC);L=dict(Af='Af tropical rainforest',Am='Am tropical monsoon',Aw='Aw tropical savanna',BWh='BWh hot desert',BWk='BWk cold desert',BSh='BSh hot steppe',BSk='BSk cold steppe',Cwa='Cwa temperate, dry winter, hot summer',Cwb='Cwb temperate, dry winter, warm summer',Cfa='Cfa temperate, no dry season, hot summer',Cfb='Cfb temperate, no dry season, warm summer',Csa='Csa temperate, dry hot summer',Csb='Csb temperate, dry warm summer',As='As tropical, dry summer')
fig,ax=plt.subplots(figsize=(7.2,4.3));
for g in others:
    for p in (g.geoms if g.geom_type=='MultiPolygon' else [g]): ax.fill(*p.exterior.xy,fc='#f0efec',ec='#c9c8c2',lw=.4)
from matplotlib.path import Path;from matplotlib.patches import PathPatch
polys=list(M.geoms) if M.geom_type=='MultiPolygon' else [M]
verts=[];codes=[]
for p in polys:
    a=np.array(p.exterior.coords);verts+=a.tolist();codes+=[Path.MOVETO]+[Path.LINETO]*(len(a)-2)+[Path.CLOSEPOLY]
clip=PathPatch(Path(verts,codes),transform=ax.transData,fc='none',ec='#3a3a38',lw=.7);ax.add_patch(clip)
used=[]
for c,g in q.groupby('Cls'):
    col=CM.get(c,'#b5b4ae');used.append(c)
    for a,b in zip(g.Lon,g.Lat):
        r=ax.add_patch(plt.Rectangle((a-.25,b-.25),.5,.5,fc=col,ec=col,lw=.1));r.set_clip_path(clip)
CT=[('Hermosillo','HMO',-1.2,.8),('Guadalajara','GDL',-4.2,-1.3),('Cuernavaca','CUE',.6,-1.8),('Mexico City','CDMX',.9,.9)]
out={}
for n,k,dx,dy in CT:
    h=open(f'work/epw/base/{k}.epw',errors='ignore').readline().split(',');la,lo=float(h[6]),float(h[7]);i=((d.Lat-la)**2+(d.Lon-lo)**2).idxmin();out[n]=(la,lo,d.Cls[i]);ax.plot(lo,la,'o',ms=7,mfc='#fcfcfb',mec='#0b0b0b',mew=1.4,zorder=5)
    ax.annotate(f'{n}\n{d.Cls[i]}',(lo,la),(lo+dx,la+dy),fontsize=8,fontweight='bold',ha='center',arrowprops=dict(arrowstyle='-',lw=.7,color='#0b0b0b'),zorder=6,bbox=dict(fc='#fcfcfb',ec='#8a8984',lw=.5,boxstyle='round,pad=.2'))
print(out);json.dump(out,open('work/map_cities.json','w'))
order=[c for c,_ in CC if c in used]+[c for c in used if c not in CM]
ax.legend(handles=[Patch(fc=CM.get(c,'#b5b4ae'),label=L.get(c,c)) for c in order],loc='center left',bbox_to_anchor=(1.0,.5),fontsize=7,frameon=False)
ax.set_xlim(-118.5,-86);ax.set_ylim(14,33);ax.set_aspect(1.08);ax.set_xlabel('Longitude (°)');ax.set_ylabel('Latitude (°)');ax.tick_params(labelsize=7)
for s in ('top','right'): ax.spines[s].set_visible(False)
fig.savefig('figures/fig00_map.pdf',bbox_inches='tight');fig.savefig('/tmp/map.png',dpi=110,bbox_inches='tight')
