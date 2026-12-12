"""Common physical inputs and observation locations, independent of both solvers."""
from paths import RESULTS_ROOT
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ROOT
sys.path[:0] = [str(LIBRARY), str(LIBRARY/'verification')]
OUT = (RESULTS_ROOT/HERE.name)
PIPES = [(-.52,-.18,.19),(.29,.41,.13)]
BETA = np.array([.16,.21])
DIFF, LAM, CHI = .65, 1.25, .1
SWITCH = 1.
ANGLES = 2*np.pi*np.arange(96)/96
SNAPS = np.array([.25,1.,1.03125,1.25,2.,4.,10.,20.,50.,100.])
EARLY = np.arange(33)/1024
OBS = np.unique(np.r_[EARLY,np.arange(65)/32,np.arange(2.125,4.01,.125),
                      np.arange(4.25,12.01,.25),np.arange(13.,101.),SNAPS])
# Two rectangular windows with independently reported norms; shared edge x=24.
NEAR = np.meshgrid(np.arange(3.,24.1,.5),np.arange(-6.,6.1,.5))
FAR = np.meshgrid(np.arange(24.,136.1,2),np.arange(-20.,20.1,2))
X,Y = (np.concatenate([g[i].ravel() for g in (NEAR,FAR)]) for i in range(2))


def grid(level):
    multiple = {'coarse':1,'fine':2,'extra':4}[level]
    times = [0.]
    for start,end,step in [(0,1/32,1/1024),(1/32,3/64,1/512),(3/64,1/16,1/256),
                           (1/16,1/8,1/128),(1/8,1/4,1/64),(1/4,2,1/32),
                           (2,4,1/16),(4,12,1/4),(12,100,1/2)]:
        dt = step/multiple
        times.extend(start+dt*np.arange(1,round((end-start)/dt)+1))
    return np.array(times)




def save(name, fluids, wall, field, **info):
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/(name+'.npz'), time=OBS,snap=SNAPS,
                        inlet_outlet=fluids, flux=wall, plume=field, **info)
