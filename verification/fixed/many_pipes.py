"""Independent port excitations and two parallel U branches in one asymmetric four-pipe layout."""
from paths import RESULTS_ROOT
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
from tdmultipole import Circle
from fem_reference import FiniteElements

PIPES = [Circle(-.54, -.22, .15), Circle(-.35, .47, .13),
         Circle(.52, .25, .17), Circle(.33, -.51, .12)]
BETA = np.array([.12, .18, .14, .16])
PAIRS = np.array([[0, 2], [1, 3]])
FRACTIONS = np.array([.35, .65])
CHI, LAM, D, P = .12, .70, .85, 2.
OUT = RESULTS_ROOT / "fixed_reference" / "working"
LEVELS = dict(coarse=(40, 6, 40, 48., .050, 80, 80),
              fine=(80, 9, 64, 64., .030, 128, 128),
              finer=(160, 11, 80, 80., .022, 176, 170))


def write(label, times, port, fluid, heat, wall):
    header = (["tau"] + [f"Y{i+1}{j+1}" for i in range(4) for j in range(4)]
              + [f"F{i+1}" for i in range(4)] + [f"Q{i+1}" for i in range(4)] + ["wall"])
    table = np.column_stack((times, port.reshape(len(times), 16), fluid, heat, wall))
    np.savetxt(OUT / (label + ".csv"), table, delimiter=",", header=",".join(header),
               comments="", fmt="%.13g")


def branch_fluids(means, power, h):
    """Direct manifold balance from branch wall means (independent FE closure)."""
    g = h[PAIRS].sum(axis=1)
    wall = (h[PAIRS] * means[PAIRS]).sum(axis=1) / g
    slopes = g / (1 + h[PAIRS[:, 1]] * CHI / FRACTIONS)
    supply = (power + slopes @ wall) / slopes.sum()
    branch_power = slopes * (supply - wall)
    fluid = np.full(4, supply)
    fluid[PAIRS[:, 1]] -= CHI * branch_power / FRACTIONS
    return fluid


def crank_nicolson(mass, k, dt):
    return splu((mass / dt + .5*k).tocsc()), (mass / dt - .5*k).tocsr()


def fem(level, startup_rate=None):
    nper, _, _, radius, spacing, nang, nr = LEVELS[level]
    nper = startup_rate or nper
    dt, steps = 1/nper, nper//20 if startup_rate else 4*nper
    label = f"startup-{level}-{nper}" if startup_rate else level
    f = FiniteElements([(c.x, c.y, c.radius) for c in PIPES], LAM, D, BETA, None,
                       spacing=spacing, nwall=nang, nr=nr, outer=radius)
    h = f.conductances
    # Port output uses integration on each actual polygonal Robin boundary.
    means = sparse.csr_matrix(f.pipe_means)
    columns = sparse.csr_matrix(f.port_columns)
    feedback = np.column_stack([branch_fluids(e, 0., h) for e in np.eye(4)])
    gain = branch_fluids(np.zeros(4), 1., h)
    correction = columns @ sparse.csr_matrix(feedback) @ means
    drive = columns @ gain
    for sign in (1, -1):
        k = f.prescribed_stiffness + sign * P * f.advection[0]
        ports_lu, ports_rhs = crank_nicolson(f.mass, k, dt)
        network_lu, network_rhs = crank_nicolson(f.mass, k-correction, dt)
        states = np.zeros((f.free, 4))
        state = np.zeros(f.free)
        port, fluid, heat, walls = [], [], [], []
        mass_step = f.mass / dt
        for index in range(steps):
            if index == 0:
                # Two implicit half steps damp the unresolved initial Robin layer.
                for _ in range(2):
                    states = ports_lu.solve(mass_step @ states + .5*f.port_columns)
                    state = network_lu.solve(mass_step @ state + .5*drive)
            else:
                states = ports_lu.solve(ports_rhs @ states + f.port_columns)
                state = network_lu.solve(network_rhs @ state + drive)
            port.append(h[:, None] * (np.eye(4) - means @ states))
            wall = means @ state
            temp = branch_fluids(wall, 1., h)
            fluid.append(temp)
            heat.append(h*(temp-wall))
            walls.append(f.wall_weights @ state)
        write(f"FE-{label}-{sign:+d}", np.arange(1, steps+1)*dt, np.array(port), fluid, heat, walls)
    print(f"{level} FE: {f.nodes} vertices, {f.triangles} triangles", flush=True)


