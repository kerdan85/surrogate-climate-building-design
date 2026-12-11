"""Hourly plant models applied to ideal-loads results (revision R1).
Chiller: water-cooled centrifugal, EnergyPlus Chiller:Electric:EIR curves (York YT 960 kW, DataSets/Chillers.idf)
rescaled to the reference COP; condenser water from a cooling tower (entering = wet bulb + 4 K approach, >= 15 C).
GSHP: water-to-water heat pump on the same curve family, condenser side = ground-loop entering fluid temperature
(undisturbed ground + 6 K at full load + long-term drift). Pumps/tower from ASHRAE 90.1 Appendix G specific powers.
Fans: specific fan power applied to the ideal-loads supply air flow (EN 16798-3 SFP 4 band)."""
import numpy as np
CAPFT=(-2.278537E-01,4.055945E-01,-3.246694E-02,3.788230E-03,-2.236584E-04,6.715520E-04)
EIRFT=(5.735924E-01,2.270414E-02,-3.331832E-03,6.025574E-03,3.245033E-04,3.229690E-05)
EIRPLR=(2.737941E-01,3.141127E-01,4.113671E-01)
TCHW=6.67;REF_TC=26.11;SIZE=1.15
COP_CH=4.5;COP_GS=5.8;N=2
COPH_CH=3.0;COPH_GS=4.0   # heating for mechanically conditioned designs: air-source heat pump / ground-source heat pump
AUX_CH=0.044   # chilled + condenser water pumps and tower fans, kWe per kWth (ASHRAE 90.1 App. G: 22 W/gpm, 19 W/gpm, 38.2 gpm/hp)
AUX_GS=0.030   # ground-loop and chilled-water pumping, kWe per kWth
SFP=1500.0     # W per m3/s
LOOP_DT=6.0;DRIFT=dict(none=0.0,base=3.0,high=6.0)   # K at year 25 (linear, then constant)
def bq(c,x,y): return c[0]+c[1]*x+c[2]*x*x+c[3]*y+c[4]*y*y+c[5]*x*y
def machine(Q,Tc,cop):
    """Q: hourly cooling (W, >=0); Tc: entering condenser temperature (C). Returns hourly electricity (W)."""
    Tc=np.clip(Tc,12.78,29.44);x=TCHW
    cap0=max(Q.max(),1.0)*SIZE/bq(CAPFT,x,REF_TC)/N   # N equal machines, together covering the peak with margin
    cap1=cap0*bq(CAPFT,x,Tc);n=np.clip(np.ceil(Q/cap1),1,N);cap=cap1*n;plr=np.clip(Q/cap,0,1.09)
    eir=bq(EIRFT,x,Tc)*np.polyval(EIRPLR[::-1],np.clip(plr,0.09,None))/cop
    P=cap*eir*np.where(plr<0.09,plr/0.09,1.0)          # cycling below minimum unloading
    return np.where(Q>0,P,0.0)
def lifetime_drift(D,life=50,ramp=25):
    y=np.arange(1,life+1);return float(np.mean(D*np.minimum(y/ramp,1.0)))
def plant(Q,Twb,Tg,flow,Qh=None):
    """Annual kWh: chiller plant (+ASHP heating), GSHP plant (three drift cases, heating included), fans."""
    Qh=np.zeros_like(Q) if Qh is None else Qh
    Pch=machine(Q,np.maximum(Twb+4.0,15.0),COP_CH)+AUX_CH*Q+Qh/COPH_CH
    out=dict(E_ch=Pch.sum()/1000,E_fan=SFP*flow.sum()/1000,heat=Qh.sum()/1000)
    cap=max(Q.max(),1.0)
    for k,D in DRIFT.items():
        eft=Tg+LOOP_DT*Q/cap+lifetime_drift(D)
        out['E_gs_'+k]=(machine(Q,eft,COP_GS)+AUX_GS*(Q+Qh)+Qh/COPH_GS).sum()/1000
    return out,Pch
