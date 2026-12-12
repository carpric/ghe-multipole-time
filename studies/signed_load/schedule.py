"""Physical inputs and observation grids for a signed-load verification."""
from paths import RESULTS_ROOT
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'flow_turns'))
from config import ANGLES, BETA, CHI, DIFF, LAM, PIPES, REGIONS, SNAPS, grid

# Piecewise constant on [start, next start).
LOAD = {0.: 1., 4.: 0., 8.: -.75, 20.: .5}
FLOW = {0.: (0., 0.), 1.: (.25, 0.), 3.: (1., 0.), 5.: (1., np.pi)}
CHECKS = np.array(sorted(set(SNAPS) | {4.03125, 8.03125, 20.03125, 24.}))
WINDOWS = ('local', 'reverse-near', 'reverse-far')
X, Y = [np.concatenate([REGIONS[name][i] for name in WINDOWS]) for i in range(2)]
RESULTS = (RESULTS_ROOT/HERE.name)


def active(schedule, time):
    return schedule[max(start for start in schedule if start <= time)]


def times(level):
    nodes = list(grid(level))
    refinement = {'coarse': 1, 'fine': 2, 'extra': 4}[level]
    for start in list(LOAD)[1:]:
        for a, b, step in ((0, 1/32, 1/1024), (1/32, 1/16, 1/256),
                           (1/16, 1/4, 1/64), (1/4, 1, 1/32),
                           (1, 2, 1/16), (2, 4, 1/8)):
            nodes.extend(start + np.arange(a, b, step/refinement))
    return np.unique(np.r_[nodes, CHECKS])


OBS = times('coarse')


def store(kind, level, continuous, offsets, flux, plume, **diagnostics):
    # Store the continuous pipe-wall contribution separately from the algebraic jumps.
    data = dict(time=OBS, snapshots=CHECKS, fluid_base=continuous, offsets=offsets,
                flux=flux, plume=plume, **diagnostics)
    for array in data.values():
        if not np.isfinite(array).all():
            raise ValueError('Nonfinite solution')
    assert np.shape(continuous) == (len(OBS),) and np.shape(flux) == (len(OBS),len(ANGLES))
    assert np.shape(plume) == (len(CHECKS),len(X))
    RESULTS.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RESULTS / f'{kind}-{level}.npz', **data)
