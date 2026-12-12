"""Paired duration-matched groundwater histories, fixed U-tube and observations."""
from paths import RESULTS_ROOT
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_u'))
from case import PIPES,BETA,DIFF,LAM,CHI,ANGLES,NEAR,FAR,X,Y,ROOT,EARLY
OUT=(RESULTS_ROOT/HERE.name)
OUT.mkdir(parents=True,exist_ok=True)
SWITCHES=(1.,3.,5.)
ORDERS = ("low-first", "high-first")
STEADY = {"conduction": 0., "steady": .5}
PROBES = np.array([-6., 6.]), np.zeros(2)
SNAPS=np.array([1.,2.,3.,4.,5.,5.03125,5.125,5.25,5.5,6.,7.,8.,10.,12.,15.,20.,30.,40.,50.,60.,75.,100.])
OBS=np.unique(np.r_[EARLY,np.arange(193)/32,np.arange(6.125,12.01,.125),np.arange(12.5,100.01,.5),SNAPS])
LAGS=np.array([.125,.25,.5,1.])


def speed(t,order):
    if t<1: return 0.
    if t<3: return .25 if order=='low-first' else 1.
    if t<5: return 1. if order=='low-first' else .25
    return .5


def grid(level):
    refinement={'coarse':1,'fine':2,'extra':4}[level]
    times=[0.]
    for a,b,h in [(0,1/32,1/1024),(1/32,3/64,1/512),(3/64,1/16,1/256),
                  (1/16,1/8,1/128),(1/8,1/4,1/64),(1/4,6,1/32),
                  (6,12,1/8),(12,100,1/2)]:
        times.extend(a+np.arange(1,round((b-a)*refinement/h)+1)*h/refinement)
    times=np.array(times)
    for order in ('low-first','high-first'):
        before=times[1:]<=5
        assert np.diff(times)[before]@np.array([speed(t,order) for t in times[:-1][before]])==2.5
    return times
