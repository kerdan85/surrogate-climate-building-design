"""Checks the setup before a full run: dependencies, base weather, checksums and one EnergyPlus simulation."""
import glob,hashlib,os,sys
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));os.chdir(R);sys.path.insert(0,'pipeline')
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
ok=True
for l in open('data/epw_sha256.txt'):
    h,f=l.split()
    if not os.path.exists(f):
        if '/base/' in f: print('MISSING',f);ok=False
    elif sha(f)!=h: print('DIFFERENT',f);ok=False
if not glob.glob('ep/EnergyPlus*/energyplus'): print('MISSING EnergyPlus: run scripts/setup.sh');ok=False
if not os.path.isdir('atlas'): print('MISSING atlas: run scripts/setup.sh');ok=False
if not ok: sys.exit(1)
os.makedirs('runs',exist_ok=True)
import model
r=model.run(dict(model.BASE,hvac='chiller'),R+'/work/epw/base/CDMX.epw')
print('Test simulation result:',r);print('Setup OK')
