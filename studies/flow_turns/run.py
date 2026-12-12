"""Spectral evolution from cold start for all constant-load single U-tube histories."""
import argparse
import gc

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from config import ANGLES, OBS, OUT, SNAPS, X, Y, History, basis, directions, grid, levels
from design import UNEQUAL
from paths import RESULTS_ROOT
from settings import LAGS, ORDERS, PROBES, STEADY, SWITCHES, X as EAST_X, Y as EAST_Y, speed
from spectral import Interval, Spectrum, projection_order, radii


def inputs(case):
    """Velocity on each interval and probe coordinates fixed to the borehole."""
    if case in STEADY:
        return {0.: (STEADY[case], 0.)}, PROBES
    if case in ORDERS:
        return {t: (speed(t, case), 0.) for t in (0., *SWITCHES)}, (EAST_X, EAST_Y)
    schedule = {0.: (0., 0.), 1.: (.25, 0.), 3.: (1., 0.)}
    if case != "east-uninterrupted":
        schedule[5.] = directions[case]
    return schedule, (X, Y)


def simulate(case, level, startup_order=None, *, exchanger=UNEQUAL, destination=None,
             velocity_intervals=None, folder=OUT):
    if velocity_intervals is None:
        schedule, probes = inputs(case)
    else:
        schedule, probes = velocity_intervals, (X, Y)
        if 0. not in schedule or not np.isin(list(schedule), grid(level)).all():
            raise ValueError("Interval boundaries must be time nodes starting at zero.")
    pipes, beta, diff, lam, chi = exchanger
    order, min_modes, overlap, _, _ = levels[level]
    times, r = grid(level), radii(level)
    if startup_order is not None:
        if case != "reverse" or level != "extra":
            raise ValueError("The startup study uses the common finest preheat.")
        order = startup_order
        times = times[times <= .25]
    w = 2*order+1
    layers = History(pipes, diff, order, np.diff(times).min(), 100.,
                     {"coarse": 270, "fine": 410, "extra": 600}[level])
    conductance = 2*np.pi*lam*np.asarray(pipes)[:,2]/beta
    drive = (1+chi*np.array([conductance[1], -conductance[0]]))/conductance.sum()
    fraction = conductance/conductance.sum()
    select = np.zeros((2*w, 2))
    select[::w] = np.eye(2)
    closure = np.eye(2*w)-select@np.tile(fraction, (2, 1))@select.T
    robin = np.repeat(beta, w)
    angular = basis(ANGLES, order)
    jumps = np.zeros((len(times)-1, 3*w))
    last, wall = np.zeros(3*w), np.zeros(w)
    ret, flux, plume = [drive[1]], [np.zeros(len(ANGLES))], []
    orders, projection, edge, wall_modes = [], [], [], [wall.copy()]
    inherited, driven, total = [], [], []
    energy = interface = 0.
    interval = spectrum = None

    for j, (a, t) in enumerate(zip(times, times[1:])):
        dt = t-a
        if a in schedule:
            pe, phi = schedule[a]
            old = None if interval is None else interval.inherit(wall)
            n, error = max(order, min_modes), 0.
            if old is not None:
                edge.append(np.max(abs(old[0][-1])))
                n, error = projection_order(old[0], r[r <= overlap], pe, phi, level)
            orders.append(n)
            projection.append(error)
            interval = spectrum = None
            gc.collect()
            print(case, level, "interval", a, "Pe", pe, "order", n, flush=True)
            spectrum = Spectrum(pe, level, r, a < max(schedule), n)
            interval = Interval(spectrum, phi, order, old)
            last_dt = None
        matrix, known = interval.prepare(dt)
        if dt != last_dt:
            T, D = layers.instant(dt)
            factor = lu_factor(np.vstack((closure@T[:2*w]-robin[:,None]*D[:2*w],
                                           lam*D[2*w:]+matrix@T[2*w:])))
        th, dh = layers.past(t, times[:j+1], jumps, last)
        rhs = np.r_[select@drive-closure@th[:2*w]+robin*dh[:2*w],
                    -lam*dh[2*w:]-matrix@th[2*w:]-known]
        density = lu_solve(factor, rhs)
        jumps[j] = density-last
        last, last_dt = density, dt
        temp = th+T@density
        wall = temp[2*w:]
        q = -lam*(dh+D@density)[2*w:]
        interval.advance(wall, dt)
        fluid = fraction@temp[:2*w:w]+drive
        energy = max(energy, abs(conductance@(fluid-temp[:2*w:w])-1))
        interface = max(interface, np.max(abs(q-matrix@wall-known)))
        if t in OBS:
            ret.append(fluid[1])
            flux.append(angular@q)
            wall_modes.append(wall.copy())
        if t in SNAPS or (startup_order is not None and t == .25):
            plume.append(interval.sample(*probes))
        if case in ORDERS and t-SWITCHES[-1] in LAGS:
            qi, qb = interval.wall_flux_terms()
            inherited.append(angular@qi)
            driven.append(angular@qb)
            total.append(angular@q)

    if startup_order is not None:
        np.savez_compressed(OUT/f"startup-order-{order}.npz", t=OBS[OBS<=.25],
                            ret=ret, flux=flux, plume_at_quarter=plume[-1])
        return
    if len(ret) != len(OBS) or len(plume) != len(SNAPS) or max(energy, interface) > 1.e-9:
        raise ArithmeticError("Incomplete or inconsistent trajectory")
    if any(not np.isfinite(values).all() for values in (ret, flux, plume)):
        raise ArithmeticError("Nonfinite trajectory")
    record = dict(t=OBS, ret=ret, angular=orders, projection_errors=projection, overlap_edge=edge)
    if destination is not None:
        # Bearing comparisons need only the scalar return and projection checks.
        np.savez_compressed(destination, **record)
        return
    record.update(snap=SNAPS, flux=flux, plume=plume, energy=energy, interface=interface)
    if case in ORDERS or case in STEADY:
        if case in ORDERS:
            np.testing.assert_allclose(np.add(inherited, driven), total, atol=2.e-11, rtol=0)
        record.update(lags=LAGS if case in ORDERS else [], inherited=inherited, driven=driven, total=total)
        folder = RESULTS_ROOT/("speed_order" if case in ORDERS else "conduction")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f"model-{level}-{case}.npz"
    else:
        record["wall"] = wall_modes
        path = folder/f"{case}-{level}.npz"
    np.savez_compressed(path, **record)
    print("Saved", path.name, "endpoint", ret[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*directions, "east-uninterrupted", *ORDERS, *STEADY])
    parser.add_argument("level", choices=levels)
    parser.add_argument("--startup-order", type=int)
    args = parser.parse_args()
    simulate(args.case, args.level, args.startup_order)
