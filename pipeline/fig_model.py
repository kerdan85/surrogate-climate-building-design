"""Case-study figure: photograph and 3D model view from the conference paper."""
import sys;sys.path.insert(0,'pipeline')
import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection as PC
from PIL import Image
import model
fig=plt.figure(figsize=(7.4,2.6))
for k,(f,t) in enumerate((('p/media/media/image4.png','(a) Library'),('p/media/media/image5.png','(b) DesignBuilder model'))):
    a=fig.add_subplot(1,2,k+1);a.imshow(Image.open(f).convert('RGB'));a.axis('off');a.set_title(t,fontsize=8,y=-.12)
fig.savefig('figures/fig0_case.pdf',dpi=300,bbox_inches='tight');fig.savefig('/tmp/case.png',dpi=110,bbox_inches='tight')
