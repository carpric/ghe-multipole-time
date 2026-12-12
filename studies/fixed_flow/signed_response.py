"""Export the signed-load verification records for plotting."""
from paths import RESULTS_ROOT
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
study_dir = root/'studies/signed_load'
sys.path.insert(0, str(study_dir))
from schedule import ANGLES, CHECKS, LOAD, OBS, REGIONS, RESULTS, WINDOWS, active

dest = RESULTS_ROOT/'plot_data'


def save(name, headings, *columns):
    np.savetxt(dest / f'signed-{name}.dat', np.column_stack(columns),
               header=headings, comments='', fmt='%.10g')


starts = [*LOAD, OBS[-1]]
intervals = list(zip(starts[:-1], starts[1:]))
# Abscissa 1 + tau permits a logarithmic display starting at physical time zero.
save('load', 'time1 q', [1+t for pair in intervals for t in pair],
     np.repeat(list(LOAD.values()), 2))
index = {}
offset = 0
for name in WINDOWS:
    x, y = REGIONS[name]
    on_axis = np.flatnonzero(np.abs(y) < 1e-10)
    if name.startswith('reverse-'):
        index[name] = (offset+on_axis, -x[on_axis])
    offset += len(x)
indices = np.concatenate([v[0] for v in index.values()])
positions = np.concatenate([v[1] for v in index.values()])
distance, unique = np.unique(np.round(positions, 10), return_index=True)
indices = indices[unique]

shown = [4,8,20,100]
angles = np.r_[np.rad2deg(ANGLES), 360.]
for method in ('spectral','fe'):
    with np.load(RESULTS/f'{method}-extra.npz') as results:
        np.testing.assert_array_equal(results['time'], OBS)
        np.testing.assert_array_equal(results['snapshots'], CHECKS)
        if method == 'spectral':
            panels = [(OBS>=a)&(OBS<=b) for a,b in intervals]
            times = np.concatenate([OBS[p] for p in panels])
            base = np.concatenate([results['fluid_base'][p] for p in panels])
            loads = np.concatenate([np.full(p.sum(),LOAD[a]) for p,(a,_) in zip(panels,intervals)])
        else:
            times = np.array([0,.125,.5,1,2,3,3.75,4.03125,4.5,5,6,7.5,8.03125,8.5,9,
                              10,12,15,19,20.03125,21,24,30,40,60,75,100])
            at = np.searchsorted(OBS,times)
            np.testing.assert_array_equal(OBS[at],times)
            base = results['fluid_base'][at]
            loads = np.array([active(LOAD,t) for t in times])
        supply, ret = (base + loads*c for c in results['offsets'])
        save(f'fluid-{method}', 'time1 supply ret', 1+times, supply, ret)
        wall = results['flux'][np.searchsorted(OBS,shown),:]
        wall = np.column_stack([wall,wall[:,0]])
        plume = results['plume'][np.searchsorted(CHECKS,shown),:][:,indices]
        wall_points = slice(None,None,8 if method=='fe' else 1)
        ground_points = slice(None,None,6 if method=='fe' else 1)
        save(f'wall-{method}', 'angle t4 t8 t20 t100', angles[wall_points], *wall[:,wall_points])
        save(f'ground-{method}', 'dist t4 t8 t20 t100', distance[ground_points], *plume[:,ground_points])
