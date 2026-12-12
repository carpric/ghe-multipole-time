"""Matched step-loaded U-tube. The circular method and FE solve the same physical inputs."""
from paths import RESULTS_ROOT
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy import sparse

from fem_reference import FiniteElements
from many_pipes import crank_nicolson

ROOT = Path(__file__).resolve().parents[1]
from tdmultipole import Circle

CASE = json.loads(Path(__file__).with_suffix(".json").read_text())
OUT = RESULTS_ROOT / "fixed_reference" / "working"
PIPES = [Circle(*row) for row in CASE["pipes"]]
BETA = np.array(CASE["robin_lengths"])
LAM, D, CHI = (CASE[k] for k in ("conductivity_ratio", "diffusivity_ratio", "circuit_drop"))
AXIS = np.linspace(*CASE["window"], CASE["grid_points"])
X, Y = np.meshgrid(AXIS, AXIS)
GROUND = np.hypot(X, Y) >= 1.
GROUT = ~GROUND
for c in PIPES:
    GROUT &= np.hypot(X-c.x, Y-c.y) >= c.radius
HEADER = "tau,supply,return,wall,Q1,Q2"


def save_history(directory, method, index, times, fluids, wall, heat):
    values = np.column_stack((times, fluids, wall, heat))
    if not np.all(np.isfinite(values)):
        raise ArithmeticError("Nonfinite temperature or heat rate")
    np.testing.assert_allclose(heat.sum(axis=1), CASE["total_power"], rtol=0, atol=2e-11)
    np.testing.assert_allclose(fluids[:, 0]-fluids[:, 1], CHI*CASE["total_power"], atol=2e-11, rtol=0)
    np.savetxt(directory/f"{method}-{index}.csv", values, delimiter=",", header=HEADER,
               fmt="%.13g", comments="")


def sample_fe(mesh, triangulation, state):
    extended = np.zeros(mesh.nodes)
    extended[:mesh.free] = state
    field = LinearTriInterpolator(triangulation, extended)(X, Y).filled(np.nan)
    field[~(GROUT | GROUND)] = np.nan
    if not np.all(np.isfinite(field[GROUT | GROUND])):
        raise ArithmeticError("Probe lies outside the solid triangulation")
    return field


def reference(level, directory, indices, outer):
    dt = 1/level["rate"]
    steps = CASE["horizon"]*level["rate"]
    mesh = FiniteElements(CASE["pipes"], LAM, D, BETA, CHI, spacing=level["fe_spacing"],
                          nwall=level["fe_angles"], nr=level["fe_radial"], outer=outer)
    triangulation = Triangulation(*mesh.coordinates.T, triangles=mesh.connectivity)
    means = sparse.csr_matrix(mesh.pipe_means)
    times = np.arange(1, steps+1)*dt
    mass = mesh.mass/dt
    power = CASE["total_power"]
    snapshots = []
    for i in indices:
        pe = CASE["peclet"][i]
        lu, rhs = crank_nicolson(mesh.mass, mesh.base+pe*mesh.advection[0], dt)
        state = np.zeros(mesh.free)
        fluids, wall, heat = np.empty((steps, 2)), np.empty(steps), np.empty((steps, 2))
        for n in range(steps):
            if n == 0:
                for _ in range(2):
                    state = lu.solve(mass@state + 0.5*power*mesh.force)
            else:
                state = lu.solve(rhs@state + power*mesh.force)
            pipe_wall = means@state
            fluids[n] = mesh.weights@pipe_wall + power*mesh.offsets
            heat[n] = mesh.conductances*(fluids[n]-pipe_wall)
            wall[n] = mesh.wall_weights@state
        save_history(directory, "fe", i, times, fluids, wall, heat)
        snapshots.append(sample_fe(mesh, triangulation, state))
        print(f"FE {directory.name} Pe={pe} completed", flush=True)
    np.savez_compressed(directory/"fe-fields.npz", axis=AXIS, fields=snapshots)
    (directory/"mesh.json").write_text(json.dumps({"nodes": mesh.nodes, "triangles": mesh.triangles},
                                                 indent=2)+"\n")


