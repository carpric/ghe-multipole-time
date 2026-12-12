from paths import RESULTS_ROOT
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/'directional_reference'),str(HERE.parent/'speed_order')]
from design import PIPES,BETA,DIFF,LAM,CHI,ANGLES,OBS,SNAPS,grid,REGIONS,X,Y
from tdmultipole.layers import basis
from grout import History
OUT=(RESULTS_ROOT/HERE.name)
OUT.mkdir(parents=True,exist_ok=True)
# Grout order, external angular order, overlap radius, radial step, contour quadrature order
levels={'coarse':(5,8,19.,1/24,6),'fine':(7,11,23.,1/40,8),'extra':(9,14,26.,1/64,10)}
directions={'reverse':(1.,np.pi),'turn':(.5,np.pi/3),'east':(1.,0.),'east-half':(.5,0.)}
