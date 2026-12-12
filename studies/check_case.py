"""Verify the single-U case entry point against the independent conduction reference."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from paths import RESULTS_ROOT
from run_case import solve

root=Path(__file__).resolve().parents[1]
case=json.loads((root/"examples/single-u.json").read_text())
case.update(pipes=[[-.52,-.18,.19,.16],[.29,.41,.13,.21]],groundwater=[[0,0,0]],
            load=[[0,1]],end=1/32,max_step=1/1024,ground_probes=[[2,0]])
out=RESULTS_ROOT/"startup"
solve(case,out)
with (out/"temperatures.csv").open() as f:
    rows=list(csv.DictReader(f))
times=np.asarray([float(row["tau"]) for row in rows])
fluids=np.array([[float(row["fluid_0"]),float(row["fluid_1"])] for row in rows])
with np.load(root/"reference/flow_turns/reverse-coarse.npz") as spectral:
    indices=np.searchsorted(spectral["t"],times)
    np.testing.assert_array_equal(spectral["t"][indices],times)
    # The full-horizon and short-horizon grout discretizations interpolate on different lag grids.
    np.testing.assert_allclose(fluids[:,1],spectral["ret"][indices],rtol=0,atol=2e-5)
with np.load(root/"reference/directional_reference/fe-extra-reverse.npz") as fe:
    indices=np.searchsorted(fe["t"],times)
    np.testing.assert_array_equal(fe["t"][indices],times)
    discrepancy=np.max(np.abs(fluids[:,1]-fe["ret"][indices]))
np.testing.assert_allclose(fluids[:,0]-fluids[:,1],case["circuit_drop"],rtol=0,atol=2e-12)
if discrepancy > 0.001:
    raise ValueError(f"Early return differs from the finest FE reference by {discrepancy:g}")
print(f"Startup verified on {len(times)} nodes; maximum absolute FE return difference {discrepancy:.6g}.")
