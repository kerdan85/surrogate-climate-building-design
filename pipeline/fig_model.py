"""Case-study figure: (a) photograph of the library, (b) EnergyPlus geometry drawn from the generated input file (as-built design)."""
import sys,re,json;sys.path.insert(0,'pipeline')
import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection as PC
from PIL import Image
import model
cal=json.load(open('work/calib.json'));p=dict(model.BASE,**dict(zip(cal['keys'],cal['results'][0][0])))
idf=model.idf(p,18.0);open('work/library_asbuilt.idf','w').write(idf)
def polys(kind):
    out=[]
    for m in re.finditer(kind+r',([^;]*);',idf,re.S):
        f=[x.strip() for x in m.group(1).replace('\n',' ').split(',')];num=[float(x) for x in f[-12:]] if kind.startswith('Fen') else None
        nums=[float(x) for x in f if re.fullmatch(r'-?\d+\.\d+',x)]
        out.append((f,np.array(nums[-3*(len(nums)//3):]).reshape(-1,3)))
    return out
fig=plt.figure(figsize=(7.4,2.9))
ax0=fig.add_axes([0.0,0.08,0.5,0.86]);ax0.imshow(Image.open('p/media/media/image4.png').convert('RGB'));ax0.axis('off');ax0.set_title('(a) Library',fontsize=8,y=-.1)
a=fig.add_axes([0.5,0.0,0.5,1.0],projection='3d');PS=[];FC=[]
for f,P in polys('BuildingSurface:Detailed'):
    if f[1]=='Floor' and float(P[:,2].min())>0.1: continue
    PS.append(P);FC.append('#e2e2e2' if f[1]=='Wall' else '#f4f4f4')
W=polys('FenestrationSurface:Detailed')
for f,P in W:
    c=np.array([22.2,25.8]);d=P[:,:2].mean(0)-c;e=P[2,:2]-P[1,:2];nrm=np.array([e[1],-e[0]]);nrm=nrm/np.linalg.norm(nrm)
    if np.dot(nrm,d)<0: nrm=-nrm
    Q=P.copy();Q[:,:2]+=nrm*0.4;PS.append(Q);FC.append('#6b87a3')
a.add_collection3d(PC(PS,facecolors=FC,edgecolors='#4a4a4a',linewidths=.2))
a.set_xlim(-5,50);a.set_ylim(-3,53);a.set_zlim(0,22);a.set_box_aspect((55,56,22),zoom=1.0);a.view_init(18,-55);a.set_axis_off();a.set_title('(b) EnergyPlus model',fontsize=8,y=0.12)
fig.savefig('figures/fig0_case.pdf',dpi=300,bbox_inches='tight');fig.savefig('/tmp/case.png',dpi=130,bbox_inches='tight')
