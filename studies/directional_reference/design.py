"""Fixed comparison protocol in geographic coordinates; angles turn counterclockwise."""
from paths import RESULTS_ROOT
from pathlib import Path
from typing import NamedTuple
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'speed_order'))
from settings import PIPES, BETA, DIFF, LAM, CHI, ANGLES, SNAPS, OBS, SWITCHES, LAGS, grid
from case import NEAR, FAR

OUT = (RESULTS_ROOT/HERE.name)
CASES = {'reverse': (1., np.pi), 'turn': (0.5, np.pi/3), 'east': (1., 0.)}

class Exchanger(NamedTuple):
    pipes: list
    beta: np.ndarray
    diffusivity_ratio: float
    conductivity_ratio: float
    circuit_drop: float


UNEQUAL = Exchanger(PIPES, BETA, DIFF, LAM, CHI)
# 75 mm borehole radius, 16 mm pipe radii, 80 mm shank spacing.
EQUAL = Exchanger([(-40/75, 0., 16/75), (40/75, 0., 16/75)],
                  np.full(2, 2*np.pi*1.6*.09*16/75),
                  (1.6/3.)/(2.4/2.4), 1.6/2.4, 2.4*100/2090)


def forcing(t, case):
    if t < 5:
        return (0. if t < 1 else .25 if t < 3 else 1.), 0.
    return CASES[case]

def coordinates():
    local = np.meshgrid(np.arange(-12., 12.01, .5), np.arange(-12., 12.01, .5))
    keep = np.hypot(*local) >= 1.05
    regions = {'local': tuple(v[keep] for v in local)}
    for name, (_, direction) in CASES.items():
        c, s = np.cos(direction), np.sin(direction)
        for label, (x, y) in [('near', NEAR), ('far', FAR)]:
            regions[name+'-'+label] = ((c*x-s*y).ravel(), (s*x+c*y).ravel())
    return regions

REGIONS = coordinates()
X, Y = (np.concatenate([p[i] for p in REGIONS.values()]) for i in (0, 1))
