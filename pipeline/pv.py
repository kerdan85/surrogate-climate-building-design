"""Campus PV credited to the library meter (302.4 kWp). PVWatts in EnergyPlus; used to convert net bills to gross demand."""
import os,subprocess,tempfile,csv,glob,shutil,numpy as np
S=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));EP=glob.glob(S+'/ep/EnergyPlus*/energyplus')[0]
IDF="""Version,25.1;
SimulationControl,No,No,No,No,Yes,No,1;
Building,PV,0,City,0.04,0.4,FullInteriorAndExterior,25,6;
Timestep,4;
RunPeriod,Y,1,1,,12,31,,Sunday,No,No,No,Yes,Yes;
GlobalGeometryRules,UpperLeftCorner,Counterclockwise,World;
Generator:PVWatts,PV1,5,302400,Standard,FixedOpenRack,0.14,TiltAzimuth,19,180,,0.4;
ElectricLoadCenter:Generators,GL,PV1,Generator:PVWatts,302400,,;
ElectricLoadCenter:Inverter:PVWatts,Inv,1.1,0.96;
ElectricLoadCenter:Distribution,ELC,GL,Baseload,0,,,,DirectCurrentWithInverter,Inv;
Output:Variable,*,Inverter AC Output Electricity Energy,Monthly;
Output:Variable,*,Generator Produced DC Electricity Energy,Monthly;
"""
def monthly(epw):
    d=tempfile.mkdtemp(dir=S+'/runs');open(d+'/pv.idf','w').write(IDF)
    subprocess.run([EP,'-w',epw,'-d',d,'-r',d+'/pv.idf'],capture_output=True)
    r=list(csv.reader(open(d+'/eplusout.csv')));h=r[0]
    i=[j for j,c in enumerate(h) if 'Inverter AC Output' in c];k=i[0] if i else [j for j,c in enumerate(h) if 'Produced DC' in c][0]
    v=np.array([float(x[k]) for x in r[1:] if x[k]])/3.6e6*(1 if i else 0.96);shutil.rmtree(d);return v  # kWh
if __name__=='__main__':
    v=monthly(S+'/work/epw/base/CDMX.epw');print(v.round(0),v.sum())
