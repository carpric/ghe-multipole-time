"""Parallel circuits coupled to the unbounded time-domain wall response."""

from time import perf_counter
import gc, sys
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from common import pipes, beta, lam, d, chi, pairs, frac, grid, ANGLES, OBS, SNAPS, X, Y, flow, save
from config import levels, History, basis
from spectral import Interval, Spectrum, projection_order, radii
from tdmultipole.circuit import LinearCircuit


def run(level, case):
    start = perf_counter()
    setup = sample = 0.0
    order, base, R, _, _ = levels[level]
    times, r = grid(level), radii(level)
    w = 2 * order + 1
    n = len(pipes)
    m = n * w
    layers = History(
        pipes, d, order, np.diff(times).min(), 100.0, {"fine": 410, "extra": 600}[level]
    )
    h = 2 * np.pi * lam * np.asarray(pipes)[:, 2] / beta
    law = LinearCircuit.parallel(pairs, frac, chi)
    feedback, load = law.eliminate(h, np.array([[1.0, 0.0, 0.0, 0.0]]))
    drive = load[0]
    pick = np.zeros((m, n))
    pick[::w] = np.eye(n)
    robin = np.repeat(beta, w)
    closure = np.eye(m) - pick @ feedback @ pick.T
    angular = basis(ANGLES, order)
    jumps = np.zeros((len(times) - 1, m + w))
    last = np.zeros(m + w)
    wall = np.zeros(w)
    fluids = [drive]
    heat = [drive * h]
    flux = [np.zeros(len(ANGLES))]
    fields = []
    orders = []
    errors = []
    edges = []
    contact = 0.0
    interval = spec = None
    setup += perf_counter() - start
    for j, (a, t) in enumerate(zip(times, times[1:])):
        dt = t - a
        if a in (0.0, 1.0, 3.0, 5.0):
            prepare = perf_counter()
            v = flow(a, case)
            pe, angle = abs(v), np.pi if v < 0 else 0.0
            initial = None if interval is None else interval.inherit(wall)
            nang, error = base, 0.0
            if initial is not None:
                edges.append(np.max(abs(initial[0][-1])))
                nang, error = projection_order(initial[0], r[r <= R], pe, angle, level)
            orders.append(nang)
            errors.append(error)
            interval = spec = None
            gc.collect()
            print(level, case, "interval", a, "speed", v, "angular order", nang, flush=True)
            spec = Spectrum(pe, level, r, a < 5, nang)
            interval = Interval(spec, angle, order, initial)
            setup += perf_counter() - prepare
            last_dt = None
        A, known = interval.prepare(dt)
        if dt != last_dt:
            T, D = layers.instant(dt)
            fac = lu_factor(
                np.vstack((closure @ T[:m] - robin[:, None] * D[:m], lam * D[m:] + A @ T[m:]))
            )
        th, dh = layers.past(t, times[: j + 1], jumps, last)
        rhs = np.r_[
            pick @ drive - closure @ th[:m] + robin * dh[:m], -lam * dh[m:] - A @ th[m:] - known
        ]
        density = lu_solve(fac, rhs)
        jumps[j] = density - last
        last, last_dt = density, dt
        temp = th + T @ density
        wall = temp[m:]
        q = -lam * (dh + D @ density)[m:]
        interval.advance(wall, dt)
        contact = max(contact, np.max(abs(q - A @ wall - known)))
        if t in OBS:
            mean = temp[:m:w]
            F = feedback @ mean + drive
            fluids.append(F)
            heat.append(h * (F - mean))
            flux.append(angular @ q)
        if t in SNAPS:
            ts = perf_counter()
            fields.append(interval.sample(X, Y))
            sample += perf_counter() - ts
    assert contact < 1e-9
    save(
        "spectral",
        level,
        case,
        fluids,
        heat,
        flux,
        fields,
        interface=contact,
        orders=orders,
        projection=errors,
        edge=edges,
        setup=setup,
        sampling=sample,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
