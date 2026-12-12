"""Optional full-history Fourier–Laguerre comparison at the finest resolution."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from paths import RESULTS_ROOT
from ground import HalfLine
from tdmultipole.layers import basis

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"studies/speed_order"))
from settings import (PIPES, BETA, DIFF, LAM, CHI, ANGLES, SNAPS, OBS, SWITCHES,
                      ORDERS, STEADY, PROBES, X, Y, grid, speed)
from grout import History


def histories():
    # Keep the same grout discretization and circuit. Only the exterior changes.
    order, radial, angular, scale = 9, 110, 30, 2.
    times = grid("extra")
    width = 2*order+1
    layers = History(PIPES, DIFF, order, np.diff(times).min(), times[-1], 600)
    h = 2*np.pi*LAM*np.array(PIPES)[:,2]/BETA
    drive = (1+CHI*np.array([h[1], -h[0]]))/h.sum()
    ratios = h/h.sum()
    select = np.zeros((2*width, 2))
    select[::width] = np.eye(2)
    closure = np.eye(2*width)-select@np.tile(ratios, (2,1))@select.T
    robin = np.repeat(BETA, width)
    wall_basis = basis(ANGLES, order)
    for case in (*STEADY, *sorted(ORDERS)):
        ground = HalfLine(radial, angular, width, scale)
        probes = PROBES if case in STEADY else (X, Y)
        last = np.zeros(3*width)
        jumps = np.zeros((len(times)-1, 3*width))
        ret, flux, plume = [drive[1]], [np.zeros(len(ANGLES))], []
        for j, (a,t) in enumerate(zip(times[:-1], times[1:])):
            dt = t-a
            pe = STEADY[case] if case in STEADY else speed(a, case)
            restart = j == 0 or (case in ORDERS and a in SWITCHES)
            matrix, known, new = ground.prepare(dt, dt if not j else a-times[j-1], pe, restart)
            if new:
                T,D = layers.instant(dt)
                factor = lu_factor(np.vstack((closure@T[:2*width]-robin[:,None]*D[:2*width],
                                              LAM*D[2*width:]+matrix@T[2*width:])))
            th,dh = layers.past(t, times[:j+1], jumps, last)
            rhs = np.r_[select@drive-closure@th[:2*width]+robin*dh[:2*width],
                        -LAM*dh[2*width:]-matrix@th[2*width:]-known]
            density = lu_solve(factor, rhs)
            jumps[j] = density-last
            last = density
            temp = th+T@density
            ground.advance(temp[2*width:])
            if t in OBS:
                ret.append(ratios@temp[:2*width:width]+drive[1])
                flux.append(wall_basis@(-LAM*(dh+D@density)[2*width:]))
            if t in SNAPS:
                plume.append(ground.probe(*probes))
        yield case, np.asarray(ret), np.asarray(flux), np.asarray(plume)


def relative(x, ref):
    def norm(v):
        return np.sqrt(np.trapezoid(np.mean(v.reshape(OBS.size,-1)**2,axis=1), x=OBS))
    return 100*norm(x-ref)/norm(ref)


if __name__ == "__main__":
    rows = []
    for case, ret, flux, plume in histories():
        study = "conduction" if case in STEADY else "speed_order"
        name = f"model-extra-{case}"
        with np.load(ROOT/"reference"/study/(name+".npz"), allow_pickle=False) as ref:
            np.testing.assert_array_equal(OBS, ref["t"])
            np.testing.assert_array_equal(SNAPS, ref["snap"])
            rows.append(dict(case=name, relative_return_pct=relative(ret,ref["ret"]),
                             relative_flux_pct=relative(flux,ref["flux"]),
                             maximum_probe_difference=np.max(abs(plume-ref["plume"]))))
        print(rows[-1], flush=True)
    with (RESULTS_ROOT/"independent-cross-check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
