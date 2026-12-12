"""Coupled grout, circuit and spectral wall calculation for a delayed reversal."""

from copy import copy
import gc
import numpy as np
from scipy.integrate import simpson
from scipy.linalg import lu_factor, lu_solve

from protocol import plan, UNEQUAL, X, Y
from config import ANGLES, History, basis, levels
from spectral import Spectrum, Interval, projection_order


def radius(level):
    _, _, edge, dr, _ = levels[level]
    tail_step = {"fine": 1 / 8, "extra": 1 / 16}[level]
    return np.r_[
        np.linspace(1, edge, round((edge - 1) / dr) + 1),
        np.arange(edge + tail_step, 140.01, tail_step),
    ]


def select_short(pe, duration):
    """Bound log amplification on the sloping spectral ray over this interval."""
    k = pe / 2
    for offset in (1.3, 0.055):
        if duration * ((k + offset) ** 2 / (1 - 0.15**2) - k * k) <= 8:
            return offset == 1.3
    raise ValueError("Check the spectral contour for this interval length.")


def weighted_wall(s, previous, wall, angle, order, reach):
    """Integrate the inherited flux after multiplying by the outgoing radial mode."""
    interval = Interval(s, angle, order)
    end = np.searchsorted(s.r, reach, side="right")
    r = s.r[:end]
    geo = s.angle - angle
    g = previous[:end] * np.exp(-s.k * (r + 1 / r)[:, None] * np.cos(geo))
    modes = g @ (basis(geo, s.n) @ s.vec) / len(geo)
    interval.old = interval.into @ wall
    interval.real_memory[:] = interval.old[:, None]
    interval.complex_memory[:] = interval.old[:, None]
    # Integrate the two uniform radial grids separately, sharing their endpoint.
    a = len(s.ro)
    for j, y in enumerate(s.profiles):
        f = modes[:, j] * r
        interval.wall_initial[j] = simpson(y[:, :a] * f[:a], x=r[:a], axis=1)
        if a < end:
            interval.wall_initial[j] += simpson(
                y[:, a - 1 : end] * f[a - 1 :], x=r[a - 1 :], axis=1
            )
    interval.initial = True
    return interval


def driven(interval):
    """Sample the wall-driven term. The inherited plume is integrated separately."""
    boundary = copy(interval)
    boundary.initial = False
    boundary._cached = None
    return boundary.sample(X, Y)


def run(turn, lev, work, *, returns_only=False):
    """Branch from one preheated state to keep the control calculations matched."""
    tag = f"{lev}-{turn}"
    times, obs, snaps = plan(turn, lev, spectral=True)
    if returns_only:
        snaps = ()
    pipes, beta, diff, lam, chi = UNEQUAL
    order, m, R, _, _ = levels[lev]
    r = radius(lev)
    width = 2 * order + 1
    layers = History(
        pipes, diff, order, np.diff(times).min(), 100.0, dict(fine=410, extra=600)[lev]
    )
    cond = 2 * np.pi * lam * np.asarray(pipes)[:, 2] / beta
    drive = (1 + chi * np.array([cond[1], -cond[0]])) / cond.sum()
    frac = cond / cond.sum()
    sel = np.zeros((2 * width, 2))
    sel[::width] = np.eye(2)
    closure = np.eye(2 * width) - sel @ np.tile(frac, (2, 1)) @ sel.T
    robin = np.repeat(beta, width)
    angular = basis(ANGLES, order)
    schedule = {0.0: (0.0, 1.0), 1.0: (0.25, 3.0), 3.0: (1.0, turn)}

    def advance(part, interval, a0, a1, state):
        jumps, last, wall, ret, flux, plume = state
        last_dt = None
        mismatch = 0.0
        for j in range(np.searchsorted(times, a0), np.searchsorted(times, a1)):
            a, t = times[j : j + 2]
            dt = t - a
            matrix, known = interval.prepare(dt)
            if dt != last_dt:
                T, D = layers.instant(dt)
                fac = lu_factor(
                    np.vstack(
                        (
                            closure @ T[: 2 * width] - robin[:, None] * D[: 2 * width],
                            lam * D[2 * width :] + matrix @ T[2 * width :],
                        )
                    )
                )
            th, dh = layers.past(t, times[: j + 1], jumps, last)
            rhs = np.r_[
                sel @ drive - closure @ th[: 2 * width] + robin * dh[: 2 * width],
                -lam * dh[2 * width :] - matrix @ th[2 * width :] - known,
            ]
            density = lu_solve(fac, rhs)
            jumps[j] = density - last
            last, last_dt = density, dt
            temp = th + T @ density
            wall = temp[2 * width :]
            q = -lam * (dh + D @ density)[2 * width :]
            interval.advance(wall, dt)
            fluid = frac @ temp[: 2 * width : width] + drive
            mismatch = max(
                mismatch,
                abs(cond @ (fluid - temp[: 2 * width : width]) - 1),
                np.max(abs(q - matrix @ wall - known)),
            )
            if t in obs:
                ret.append(fluid[1])
                flux.append(angular @ q)
            if t in snaps and part != "short-radius":
                plume.append(
                    interval.sample(X, Y) if part in ("before", "continuous") else driven(interval)
                )
        if mismatch >= 1e-9:
            raise ArithmeticError("Circuit or interface imbalance")
        print(tag, part, a0, a1, "end return", fluid[1], "defect", mismatch, flush=True)
        return jumps, last, wall, ret, flux, plume

    def save(part, state):
        _, _, _, ret, flux, plume = state
        assert len(ret) == len(obs) and (len(plume) == len(snaps) or part == "short-radius")
        assert all(np.isfinite(v).all() for v in (ret, flux, plume))
        if returns_only:
            np.savez_compressed(work / f"{part}-{tag}.npz", t=obs, ret=ret)
            return
        np.savez_compressed(
            work / f"{part}-{tag}.npz", t=obs, ret=ret, flux=flux, snap=snaps, plume=plume
        )

    state = (
        np.zeros((len(times) - 1, 3 * width)),
        np.zeros(3 * width),
        np.zeros(width),
        [drive[1]],
        [np.zeros(len(ANGLES))],
        [],
    )
    interval = None
    for a, (pe, end) in schedule.items():
        old = None if interval is None else interval.inherit(state[2])
        n = m if old is None else projection_order(old[0], r[r <= R], pe, 0.0, lev)[0]
        interval = spec = None
        gc.collect()
        short = select_short(pe, end - a)
        spec = Spectrum(pe, lev, r, short, n)
        interval = Interval(spec, 0.0, order, old)
        state = advance("before", interval, a, end, state)
    # Geographic temperature, well scaled on the complete sampling interval.
    prev = (interval.radial_scaled() @ spec.ang.T) * np.exp(
        spec.k * (r + 1 / r)[:, None] * (np.cos(spec.angle) - 1)
    )
    peak = np.max(abs(prev), axis=1)
    radius_target = {"fine": 1.0e-8, "extra": 1.0e-11}[lev]
    end = max(R, 2 * np.ceil((r[np.where(peak >= radius_target)[0][-1]] + 2) / 2))
    if end > r[-1] or peak[r >= end].max() >= radius_target:
        raise ValueError("Increase the radial sampling extent for this initial field.")
    if not returns_only:
        np.savez_compressed(
            work / f"initial-{tag}.npz", r=r, temp=prev, angle=spec.angle, radius=end
        )
    if turn == 5:
        # Early overlap test needs a lower contour on the long final interval.
        interval = spec = None
        gc.collect()
        spec = Spectrum(1.0, lev, r, False, n)
    trials = [("reverse", np.pi, end)]
    if turn != 5 and lev == "extra":
        trials.extend(
            [("continuous", None, end), ("identity", 0.0, end), ("short-radius", np.pi, 26.0)]
        )
    if returns_only:
        trials = trials[:2]
    for name, angle, reach in trials:
        restart = (
            interval if angle is None else weighted_wall(spec, prev, state[2], angle, order, reach)
        )
        save(name, advance(name, restart, turn, 100.0, tuple(v.copy() for v in state)))
