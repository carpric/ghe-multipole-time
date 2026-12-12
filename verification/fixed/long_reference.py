"""Independent fitted P1 references, including the force and the circuit feedback."""

import argparse
import numpy as np
from matplotlib.tri import Triangulation
from scipy import sparse
from common import OUT, TIMES, inputs, label, many, oblique, probes
from fem_reference import FiniteElements


def calculate(n, pe, level):
    config = {
        "base": (0.033, 144, 228, 180.0, 64),
        "fine": (0.024, 224, 330, 240.0, 128),
        "extent": (0.024, 224, 365, 420.0, 128),
        "extra": (0.019, 336, 465, 320.0, 192),
    }
    spacing, angles, rings, outer, rate = config[level]
    circles, d, lam, beta = inputs(n)
    geom = [(c.x, c.y, c.radius) for c in circles]
    fe = FiniteElements(
        geom,
        lam,
        d,
        beta,
        oblique.CHI if n == 2 else None,
        spacing=spacing,
        nwall=angles,
        nr=rings,
        outer=outer,
    )
    means = sparse.csr_matrix(fe.pipe_means)
    ports = sparse.csr_matrix(fe.port_columns)
    h = fe.conductances
    if n == 2:
        mat = fe.base
        drive = fe.force[:, None]
    elif n == 3:
        mat = fe.prescribed_stiffness
        drive = fe.port_columns
    else:
        f = np.column_stack([many.branch_fluids(e, 0.0, h) for e in np.eye(n)])
        mat = fe.prescribed_stiffness - ports @ sparse.csr_matrix(f) @ means
        drive = (ports @ many.branch_fluids(np.zeros(n), 1.0, h))[:, None]
    k = mat + pe * fe.advection[0]
    # Group independent prescribed-temperature excitations in the same linear solve.
    if n == 4 and abs(pe) == 2:
        matrices = [
            (k, drive),
            (fe.prescribed_stiffness + pe * fe.advection[0], fe.port_columns),
        ]
    else:
        matrices = [(k, drive)]
    r, x, y = probes(pe)
    tri = Triangulation(*fe.coordinates.T, triangles=fe.connectivity)
    locator = tri.get_trifinder()
    ids = locator(x, y)
    if (ids < 0).any():
        raise ValueError("Outside mesh")
    nodes = fe.connectivity[ids]
    pts = fe.coordinates[nodes]
    mat = np.stack((pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=2)
    bary = np.linalg.solve(mat, (np.column_stack([x, y]) - pts[:, 0])[..., None])[
        :, :, 0
    ]
    weights = np.column_stack((1 - bary.sum(axis=1), bary))
    result = {}
    for j, (op, force) in enumerate(matrices):
        state = np.zeros((fe.free, force.shape[1]))
        histories = []
        ports_out = []
        heat = []
        plume = []
        initial = True
        for start, end, dt in [
            (0, 4, 1 / rate),
            (4, 6, 1 / (rate // 4)),
            (6, 10, 1 / (rate // 8)),
            (10, 20, 1 / (rate // 16)),
            (20, 100, 4 / (rate // 16)),
        ]:
            lu, rhs = many.crank_nicolson(fe.mass, op, dt)
            mass = fe.mass / dt
            for i in range(round((end - start) / dt)):
                if initial:
                    for _ in range(2):
                        state = lu.solve(mass @ state + 0.5 * force)
                    initial = False
                else:
                    state = lu.solve(rhs @ state + force)
                now = start + (i + 1) * dt
                if np.min(abs(TIMES - now)) > 1e-9:
                    continue
                m = means @ state
                if n == 2:
                    temp = (fe.weights @ m) + fe.offsets[:, None]
                elif n == 4 and j == 0:
                    temp = many.branch_fluids(m[:, 0], 1.0, h)[:, None]
                else:
                    temp = np.eye(n)
                histories.append(now)
                ports_out.append(temp)
                heat.append(h[:, None] * (temp - m))
                plume.append(np.einsum("qi,qik->qk", weights, state[nodes]))
        np.testing.assert_allclose(histories, TIMES)
        prefix = "port_" if j == 1 or n == 3 else ""
        result.update(
            {
                prefix + "fluid": ports_out,
                prefix + "heat": heat,
                prefix + "field": plume,
            }
        )
    path = OUT / f"fe-{label(n,pe)}-{level}.npz"
    np.savez_compressed(
        path, time=histories, radius=r, x=x, y=y, outer=outer, nodes=fe.nodes, **result
    )
    print(path.name, fe.nodes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pipes", type=int)
    p.add_argument("pe", type=float)
    p.add_argument("level")
    a = p.parse_args()
    calculate(a.pipes, a.pe, a.level)
