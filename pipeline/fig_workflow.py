"""Black-and-white workflow figure: writes an editable draw.io file and a matching PDF for the article."""
import xml.sax.saxutils as X,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
W,H,GX,GY,M=190,112,36,46,20
def pos(c,r): return M+c*(W+GX),M+r*(H+GY)
B=[('w','Weather',['36 EPW files','4 cities, 4 SSPs,','2 horizons + base'],0,0,0),
('m','EnergyPlus model',['with plant model;','calibrated to','gross demand'],1,0,0),
('s','Sampling',['200 designs','(128 Sobol + 72 infill)','× 36 = 7200 runs'],2,0,0),
('t','Level 1: tuning',['TPE, 100 trials,','grouped 3-fold CV'],3,0,1),
('e','MLP ensemble',['5 members;','unseen-design tests'],4,0,0),
('n','Level 2: search',['NSGA-II, 12,000','designs per climate'],4,1,1),
('v','EnergyPlus check',['540 candidates;','selection per climate'],3,1,0),
('r','Robust design',['regret shortlist and','direct robust search'],2,1,0),
('x','Cross-climate test',['all designs ×','all climates'],1,1,0),
('o','Outputs',['Cost, carbon and','discomfort;','uncertainty tests'],0,1,0),
('c','Screening',['10,240 designs','per climate; Sobol'],4,2,1),
('d','Decision test',['5 surrogates,','equal tuning,','3 seeds'],3,2,0)]
A=[('w','m'),('m','s'),('s','t'),('t','e'),('e','n'),('n','v'),('v','r'),('r','x'),('x','o'),('n','c'),('v','d')]
P={b[0]:b for b in B}
cells=[]
for k,h,t,c,r,th in B:
    x,y=pos(c,r);v=f'<b>{h}</b><br>'+'<br>'.join(t)
    cells.append(f'<mxCell id="{k}" value="{X.quoteattr(v)[1:-1]}" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#000000;fontColor=#000000;fontSize=13;fontFamily=Helvetica;strokeWidth={3 if th else 1};" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{W}" height="{H}" as="geometry"/></mxCell>')
for i,(a,b) in enumerate(A):
    cells.append(f'<mxCell id="a{i}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#000000;strokeWidth=1;endArrow=block;endFill=1;" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
pw=2*M+5*W+4*GX;ph=2*M+3*H+2*GY
xml=f'<mxfile host="app.diagrams.net"><diagram name="Workflow" id="wf"><mxGraphModel dx="1200" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{pw}" pageHeight="{ph}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>'
open('figures/fig1_workflow.drawio','w',encoding='utf8').write(xml)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.4,7.4*ph/pw));ax.set_xlim(0,pw);ax.set_ylim(ph,0);ax.axis('off')
for k,h,t,c,r,th in B:
    x,y=pos(c,r);ax.add_patch(Rectangle((x,y),W,H,fc='white',ec='black',lw=1.8 if th else .7))
    n=len(t)+1;ls=20;y0=y+H/2-(n-1)*ls/2
    ax.text(x+W/2,y0,h,ha='center',va='center',fontsize=6.2,fontweight='bold',color='black')
    for i,l in enumerate(t): ax.text(x+W/2,y0+(i+1)*ls,l,ha='center',va='center',fontsize=5.8,color='black')
for a,b in A:
    ca,ra=P[a][3],P[a][4];cb,rb=P[b][3],P[b][4];xa,ya=pos(ca,ra);xb,yb=pos(cb,rb)
    if ra==rb: s=(xa+W,ya+H/2) if cb>ca else (xa,ya+H/2);e=(xb,yb+H/2) if cb>ca else (xb+W,yb+H/2)
    else: s=(xa+W/2,ya+H);e=(xb+W/2,yb)
    ax.annotate('',xy=e,xytext=s,arrowprops=dict(arrowstyle='-|>',color='black',lw=.8,shrinkA=0,shrinkB=0))
fig.savefig('figures/fig1_workflow.pdf',bbox_inches='tight',pad_inches=.02);fig.savefig('figures/fig1_workflow.png',dpi=250,bbox_inches='tight',pad_inches=.02)
