"""P1 FE, direct elimination by conservation at each manifold."""

from time import perf_counter
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from matplotlib.tri import Triangulation
from common import pipes, beta, lam, d, chi, pairs, frac, grid, ANGLES, OBS, SNAPS, X, Y, flow, save
from fem_reference import FiniteElements
from finite_elements import wall_operators


def run(level, case):
    start = perf_counter()
    step, nw, nr, outer = {"fine": (0.028, 160, 250, 224.0), "extra": (0.019, 224, 350, 240.0)}[
        level
    ]
    f = FiniteElements(pipes, lam, d, beta, None, spacing=step, nwall=nw, nr=nr, outer=outer)
    h = f.conductances

    def fluid(wall, load=1.0):
        g = h[pairs].sum(axis=1)
        mean = (h[pairs] * wall[pairs]).sum(axis=1) / g
        eff = g / (1 + chi * h[2:] / frac)
        S = (load + eff @ mean) / eff.sum()
        return np.r_[S, S, S - chi * eff * (S - mean) / frac]

    feedback = np.column_stack([fluid(e, 0.0) for e in np.eye(4)])
    means = sparse.csr_matrix(f.pipe_means)
    B = sparse.csr_matrix(f.port_columns)
    base = f.prescribed_stiffness - B @ sparse.csr_matrix(feedback) @ means
    force = B @ fluid(np.zeros(4))
    tri = Triangulation(*f.coordinates.T, triangles=f.connectivity)
    cells = tri.get_trifinder()(X, Y)
    assert min(cells) >= 0
    nodes = f.connectivity[cells]
    pts = f.coordinates[nodes]
    jac = (pts[:, 1:] - pts[:, 0, None]).transpose(0, 2, 1)
    uv = np.linalg.solve(jac, (np.column_stack((X, Y)) - pts[:, 0])[:, :, None])[:, :, 0]
    weights = np.column_stack((1 - uv.sum(axis=1), uv))
    recover = wall_operators(f, nw)
    mass = f.mass
    solve_rate = splu(mass.tocsc()).solve
    grout = f.connectivity[: len(f.connectivity) - len(f.ground_triangles)]
    e1, e2 = (f.coordinates[grout[:, i]] - f.coordinates[grout[:, 0]] for i in (1, 2))
    cap = lam / d * abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 6
    storage = np.bincount(grout.ravel(), weights=np.repeat(cap, 3), minlength=f.free)
    times = grid(level)
    state = np.zeros(f.free)
    first = fluid(np.zeros(4))
    temp = [first]
    heat = [h * first]
    flux = [np.zeros(len(ANGLES))]
    maps = []
    key = None
    defect = 0.0
    print("FE vertices", f.nodes, case, level, flush=True)
    for a, t in zip(times[:-1], times[1:]):
        dt = t - a
        p = flow(a, case)
        if (p, dt) != key:
            key = p, dt
            k = base + p * f.advection[0]
            lu = splu((mass + dt / 2 * k).tocsc())
            right = mass - dt / 2 * k
        if a in (0.0, 1.0, 3.0, 5.0):
            for _ in range(2):
                state = lu.solve(mass @ state + dt / 2 * force)
        else:
            state = lu.solve(right @ state + dt * force)
        if t in OBS:
            m = means @ state
            F = fluid(m)
            temp.append(F)
            heat.append(h * (F - m))
            rate = solve_rate(force - k @ state)
            q = recover(state, p, rate)
            flux.append(np.interp(ANGLES, np.arange(nw) * 2 * np.pi / nw, q, period=2 * np.pi))
            defect = max(defect, abs(1 - storage @ rate - 2 * nw * np.sin(np.pi / nw) * q.mean()))
        if t in SNAPS:
            maps.append(np.sum(weights * state[nodes], axis=1))
    assert defect < 1e-7
    save(
        "fe",
        level,
        case,
        temp,
        heat,
        flux,
        maps,
        balance=defect,
        nodes=f.nodes,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
