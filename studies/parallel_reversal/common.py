"""Parallel U-tube geometry, branch flow fractions and observation points."""

from pathlib import Path
import sys
import numpy as np
from paths import RESULTS_ROOT

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "flow_turns"))
from config import ANGLES, OBS, SNAPS, grid, REGIONS

out = RESULTS_ROOT / here.name
out.mkdir(exist_ok=True, parents=True)
pipes = [(-0.54, -0.22, 0.15), (-0.35, 0.47, 0.13), (0.52, 0.25, 0.17), (0.33, -0.51, 0.12)]
beta = np.array([0.12, 0.18, 0.14, 0.16])
lam, d, chi = 0.7, 0.85, 0.12
pairs = np.array([[0, 2], [1, 3]])
frac = np.array([0.35, 0.65])
X, Y = REGIONS["local"]


def flow(a, case):
    if case not in ("east", "reverse"):
        raise ValueError(case)
    if a < 1:
        return 0.0
    if a < 3:
        return 0.25
    return -1.0 if a >= 5 and case == "reverse" else 1.0


def check_state(temp, heat, flux, fields):
    F, Q = np.asarray(temp), np.asarray(heat)
    assert F.shape == Q.shape == (len(OBS), 4)
    assert np.shape(flux) == (len(OBS), len(ANGLES))
    assert np.shape(fields) == (len(SNAPS), len(X))
    assert all(np.all(np.isfinite(z)) for z in [F, Q, flux, fields])
    err = max(
        np.max(abs(F[:, 0] - F[:, 1])),
        np.max(abs(Q.sum(axis=1) - 1)),
        np.max(abs((F[:, :2] - F[:, 2:]) * frac - chi * (Q[:, :2] + Q[:, 2:]))),
    )
    assert err < 1e-9
    return err


def save(method, level, case, temp, heat, flux, fields, **kwargs):
    F, Q = np.asarray(temp), np.asarray(heat)
    err = check_state(F, Q, flux, fields)
    np.savez_compressed(
        out / f"{method}-{level}-{case}.npz",
        t=OBS,
        snap=SNAPS,
        F=F,
        Q=Q,
        flux=flux,
        field=fields,
        closure=err,
        **kwargs,
    )
    print(method, level, case, "at 100", F[-1], Q[-1], "balance", err, flush=True)
