"""Advance a parallel U-tube circuit under piecewise constant load and groundwater."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "studies/flow_turns"))
from config import History, basis, levels
from spectral import Interval, Spectrum, projection_order, radii
from tdmultipole.circuit import LinearCircuit


def schedule(entries, columns, end):
    rows = np.asarray(entries, dtype=float)
    if (rows.ndim != 2 or rows.shape[1] != columns or not len(rows) or
            not np.isfinite(rows).all() or rows[0, 0] != 0 or rows[-1, 0] >= end or
            np.any(np.diff(rows[:, 0]) <= 0)):
        raise ValueError("Schedules must start at zero and increase strictly before the endpoint.")
    return {row[0]: row[1:] for row in rows}


def solve(case, output):
    geom = np.asarray(case["pipes"], dtype=float)
    if geom.ndim != 2 or geom.shape[1] != 4 or not len(geom) or not np.isfinite(geom).all():
        raise ValueError("Each pipe requires finite x, y, radius and beta.")
    xy, r, beta = geom[:, :2], geom[:, 2], geom[:, 3]
    spacing = np.linalg.norm(xy[:, None] - xy, axis=2) - r[:, None] - r
    if (min(r.min(), beta.min()) <= 0 or np.any(np.linalg.norm(xy, axis=1)+r >= 1)
            or np.any(spacing[np.triu_indices(len(r), 1)] <= 0)):
        raise ValueError("Positive separated pipes must lie strictly inside the borehole.")
    lam, d, chi, end, step = (float(case[k]) for k in
        ("conductivity_ratio", "grout_diffusivity", "circuit_drop", "end", "max_step"))
    if not np.isfinite([lam,d,chi,end,step]).all() or min(lam,d,chi,end,step) <= 0:
        raise ValueError("Positive finite thermal, circuit and time scales are required.")
    flows, loads = schedule(case["groundwater"], 3, end), schedule(case["load"], 2, end)
    if any(pe < 0 for pe, _ in flows.values()):
        raise ValueError("Use nonnegative Pe and a bearing in degrees.")
    probes = np.asarray(case["ground_probes"], dtype=float).reshape(-1, 2)
    radius = np.linalg.norm(probes, axis=1)
    if not np.isfinite(probes).all() or np.any((radius < 1) | (radius > 140)):
        raise ValueError("Ground probes must lie between one and 140 borehole radii.")
    breaks = sorted(set(flows) | set(loads) | {end})
    times = np.concatenate(([0.], *[np.linspace(a,b,int(np.ceil((b-a)/step))+1)[1:]
                                      for a,b in zip(breaks,breaks[1:])]))
    level = case.get("resolution","coarse")
    order, external, overlap, _, _ = levels[level]
    radial = radii(level)
    # The full overlap is required at a transfer. Omit unused far-field output points.
    radial = radial[radial <= max(overlap+1, float(radius.max(initial=1))+1)]
    w = 2*order+1
    pipes, n = len(r), len(r)*w
    layers = History(geom[:, :3],d,order,np.diff(times).min(),end,
                     {"coarse":270, "fine":410, "extra":600}[level])
    unit = np.zeros((1,pipes))
    unit[0,0] = 1.
    h = 2*np.pi*lam*r/beta
    feedback, drive = LinearCircuit.parallel(case["pairs"],case["fractions"],chi).eliminate(h,unit)
    drive = drive[0]
    mean = np.eye(n)[:,::w]
    closure = np.eye(n) - mean@feedback@mean.T
    robin = np.repeat(beta,w)
    jumps = np.zeros((len(times)-1,n+w))
    last = np.zeros(n+w)
    wall = np.zeros(w)
    angles = np.arange(0,360,5)
    to_angles = basis(np.deg2rad(angles),order)
    fluid_rows = [[0., *list(drive*loads[0][0]), *list(np.zeros(len(probes)))]]
    flux_rows = [[0., *np.zeros(len(angles))]]
    transfers = []
    interval = None
    for j,(a,t) in enumerate(zip(times[:-1],times[1:])):
        dt = t-a
        if a in loads:
            load = loads[a][0]
        if a in flows:
            pe,bearing = flows[a]
            phi = np.deg2rad(bearing)
            inherited = interval.inherit(wall) if interval is not None else None
            angular = external
            if inherited is not None:
                edge = float(np.max(abs(inherited[0][-1])))
                angular, mismatch = projection_order(inherited[0],radial[radial<=overlap],pe,phi,level)
                transfers.append(dict(time=a, overlap_edge=edge, projection_error=float(mismatch)))
            interval = Interval(Spectrum(pe,level,radial,a<max(flows),angular),phi,order,inherited)
            previous_dt = None
        S, known = interval.prepare(dt)
        if dt != previous_dt:
            T,D = layers.instant(dt)
            factor = lu_factor(np.vstack((closure@T[:n]-robin[:,None]*D[:n], lam*D[n:]+S@T[n:])))
            previous_dt = dt
        th,dh = layers.past(t,times[:j+1],jumps,last)
        density = lu_solve(factor,np.r_[mean@drive*load-closure@th[:n]+robin*dh[:n],
                                        -lam*dh[n:]-S@th[n:]-known])
        jumps[j], last = density-last, density
        temp, derivative = th+T@density, dh+D@density
        wall = temp[n:]
        q = -lam*derivative[n:]
        interval.advance(wall,dt)
        wall_means = temp[:n:w]
        fluid = feedback@wall_means+drive*load
        if (abs(h@(fluid-wall_means)-load)>1e-8 or np.max(abs(q-S@wall-known))>1e-8):
            raise ArithmeticError("Heat balance or wall transmission failed.")
        field = interval.sample(*probes.T) if len(probes) else []
        fluid_rows.append([t,*fluid,*field])
        flux_rows.append([t,*(to_angles@q)])
    output.mkdir(parents=True,exist_ok=True)
    for name,head,rows in [
        ("temperatures",["tau",*[f"fluid_{i}" for i in range(pipes)],
                         *[f"ground_{i}" for i in range(len(probes))]],fluid_rows),
        ("wall-flux",["tau",*[f"deg_{a}" for a in angles]],flux_rows)]:
        if not np.isfinite(rows).all():
            raise ArithmeticError("Nonfinite response; review resolution and flow range.")
        with (output/(name+".csv")).open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(head)
            writer.writerows(rows)
    (output/"transfer.json").write_text(json.dumps(transfers,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("--out",type=Path,default=Path("results/case"))
    args=parser.parse_args()
    solve(json.loads(args.case.read_text()),args.out)
