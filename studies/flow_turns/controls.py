"""Compute the return for a turn and the two matching fixed bearings."""
import argparse
from time import perf_counter

import numpy as np

from config import OBS, directions, grid
from design import EQUAL, UNEQUAL, forcing
from paths import RESULTS_ROOT

OUT = RESULTS_ROOT / "bearings"
CASES = {"reverse": ("reverse", "east", UNEQUAL),
         "turn": ("turn", "east-half", UNEQUAL),
         "equal": ("reverse", "east", EQUAL)}


def read(path):
    with np.load(path, allow_pickle=False) as record:
        np.testing.assert_array_equal(record["t"], OBS)
        ret = record["ret"]
        if ret.shape != OBS.shape or not np.isfinite(ret).all():
            raise ValueError(f"Invalid return in {path}")
        return ret


def compute(case, method, reuse=False):
    turn, east, layout = CASES[case]
    _, bearing = directions[turn]
    folder = OUT / case
    folder.mkdir(parents=True, exist_ok=True)
    roles = ("turn", "east", "fixed")
    paths = {role: folder/f"{method}-{role}.npz" for role in roles}
    if reuse and case != "equal":
        # Only within a full recalculation, reuse histories just produced in that run.
        if method == "spectral":
            paths["turn"] = RESULTS_ROOT/"flow_turns"/f"{turn}-extra.npz"
            paths["east"] = RESULTS_ROOT/"flow_turns"/f"{east}-extra.npz"
        else:
            paths["turn"] = RESULTS_ROOT/"directional_reference"/f"fe-extra-{turn}.npz"
            paths["east"] = (RESULTS_ROOT/"directional_reference/fe-extra-east.npz" if east=="east"
                             else RESULTS_ROOT/"speed_order/fe-extra-low-first.npz")
        roles = ("fixed",)

    if method == "spectral":
        from run import simulate
        # Rotate the axes for a constant final bearing. Only the return is compared.
        pipes = np.array(layout.pipes)
        z = (pipes[:,0]+1j*pipes[:,1])*np.exp(-1j*bearing)
        rotated = layout._replace(pipes=np.column_stack((z.real,z.imag,pipes[:,2])).tolist())
        for role in roles:
            start = perf_counter()
            simulate(turn if role=="turn" else east, "extra",
                     exchanger=rotated if role=="fixed" else layout, destination=paths[role])
            print(case, method, role, "seconds", perf_counter()-start, flush=True)
    else:
        from solve import fe_run
        # Keep the FE geometry fixed. Give the flow its geographic bearing.
        def velocity(t, role):
            pe, angle = forcing(t,turn)
            return pe, {"turn": angle, "east": 0., "fixed": bearing}[role]

        for role in roles:
            start = perf_counter()
            fe_run("extra", exchanger=layout, orders=[role], velocity=velocity, destination=folder)
            print(case, method, role, "seconds", perf_counter()-start, flush=True)
    collect(case, method, paths)


def collect(case, method, paths):
    keys = ("angular", "overlap_edge", "projection_errors") if method == "spectral" else ("nodes",)
    with np.load(paths["turn"], allow_pickle=False) as source:
        diagnostics = {k: source[k] for k in keys}
    np.savez_compressed(OUT/f"{case}-{method}.npz", t=OBS, **diagnostics,
                        **{role:read(path) for role,path in paths.items()})


def time_reversal(method):
    """Include the complete thermal field evaluation and output in the timed run."""
    if method == "spectral":
        from run import simulate
        start = perf_counter()
        simulate("reverse", "extra")
    else:
        from solve import fe_run
        (RESULTS_ROOT/"directional_reference").mkdir(exist_ok=True)
        start = perf_counter()
        fe_run("extra", orders=["reverse"])
    seconds = perf_counter()-start
    (RESULTS_ROOT/f"{method}.csv").write_text(
        f"method,panels,seconds\n{method},{len(grid('extra'))-1},{seconds}\n")
    print(method, "reversal including output (s)", seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("spectral","fe"))
    p.add_argument("case", choices=[*CASES, "timing"])
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if args.case == "timing":
        time_reversal(args.method)
    else:
        compute(args.case, args.method, args.reuse)
