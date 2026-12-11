"""Post-processing: energy, life-cycle cost and carbon from simulated loads. Parameters documented in paper Table."""
import numpy as np
AREA_TOT=12561.0;COND=10030.8;FACADE=4*51*3.5*4  # storeys P1-P4 facade area (m2)
PB_FAC=844.5;FAC=FACADE+PB_FAC
import json,os
_c=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'work','calib2.json')
LPD_AB=dict(zip(json.load(open(_c))['keys'],json.load(open(_c))['results'][0][0])).get('lpd',8.0) if os.path.exists(_c) else 7.08
TARIFF=0.12;DISC=0.05;LIFE=50;EF=0.45;EMB_BASE=443.0*AREA_TOT
C_WALL={'none':20,'code':110,'sota':256};C_GLZ={'single':133,'double':192,'triple':873}
C_HVAC={'chiller':264,'gshp':293,'nv':30};C_STRUCT=1380.0
EMB_GLZ={'single':15*1.2,'double':30*1.2,'triple':45*1.2};EMB_WALL={'none':0,'code':8,'sota':20}
OM={'chiller':0.02,'gshp':0.02,'nv':0.01}
def capex(wwr,wall,glazing,hvac,lpd):
    Ag=FAC*wwr/100;Aw=FAC-Ag
    return C_STRUCT*AREA_TOT+Ag*C_GLZ[glazing]+Aw*C_WALL[wall]+C_HVAC[hvac]*COND+72.0*(LPD_AB/lpd)*COND
def embodied(wwr,wall,glazing):
    Ag=FAC*wwr/100;Aw=FAC-Ag
    return EMB_BASE+(Ag*EMB_GLZ[glazing]-FAC*0.9*EMB_GLZ['double'])+Aw*EMB_WALL[wall]
def plant_el(hvac,E_ch,E_gs,E_fan):
    """Annual plant electricity (kWh) from the hourly plant model (plant.py): chiller plant or GSHP plant, plus fans."""
    return 0.0 if hvac=='nv' else (E_ch if hvac=='chiller' else E_gs)+E_fan
def elec(pl,light,equip):
    return light+equip+pl
def pvf(r=DISC,n=LIFE): return (1-(1+r)**-n)/r
def lcc(cx,E,hvac,r=DISC,t=TARIFF):
    h=C_HVAC[hvac]*COND
    rep=h*sum((1+r)**-y for y in (25,))
    return cx+pvf(r)*(E*t+OM[hvac]*h)+rep
def lcca(emb,E,ef=EF): return emb+LIFE*E*ef
