"""Direct signed pipe forcing in the spectral grout/ground boundary solve."""
import argparse

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from schedule import (ANGLES, BETA, CHI, DIFF, LAM, PIPES, X, Y, FLOW, LOAD,
                      CHECKS, OBS, active, times, store)
from config import History, basis, levels
from spectral import Interval, Spectrum, projection_order, radii


def simulate(level):
    grid = times(level)
    order, external, overlap, _, _ = levels[level]
    width = 2*order+1
    layers = History(PIPES, DIFF, order, np.diff(grid).min(), grid[-1],
                     {'fine':410, 'extra':600}[level])
    h = 2*np.pi*LAM*np.array(PIPES)[:,2]/BETA
    offsets = (1 + CHI*np.array([h[1], -h[0]]))/h.sum()
    weights = h/h.sum()
    mean = np.zeros((2*width,2))
    mean[::width] = np.eye(2)
    closure = np.eye(2*width) - mean@np.tile(weights,(2,1))@mean.T
    robin = np.repeat(BETA,width)
    angles = basis(ANGLES,order)
    radius = radii(level)
    jumps = np.zeros((len(grid)-1,3*width))
    last = np.zeros(3*width)
    wall = np.zeros(width)
    fluid_base, flux, plumes = [0.], [np.zeros(len(ANGLES))], []
    energy = interface = 0.
    edges, mismatches, orders = [], [], []
    stage = None
    observed, fields = set(OBS), set(CHECKS)
    for j,(a,t) in enumerate(zip(grid[:-1],grid[1:])):
        dt = t-a
        load = active(LOAD,a)
        if a in FLOW:
            old = stage.inherit(wall) if stage is not None else None
            stage = None
            pe, phi = FLOW[a]
            n, mismatch = external, 0.
            if old is not None:
                edges.append(np.max(np.abs(old[0][-1])))
                n, mismatch = projection_order(old[0],radius[radius<=overlap],pe,phi,level)
            orders.append(n)
            mismatches.append(mismatch)
            stage = Interval(Spectrum(pe,level,radius,a<max(FLOW),n),phi,order,old)
            previous_dt = None
            print(f'{level}: flow interval {a:g}, angular order {n}',flush=True)
        S, known = stage.prepare(dt)
        if dt != previous_dt:
            T,D = layers.instant(dt)
            factor = lu_factor(np.vstack((closure@T[:2*width]-robin[:,None]*D[:2*width],
                                          LAM*D[2*width:]+S@T[2*width:])))
            previous_dt = dt
        th,dh = layers.past(t,grid[:j+1],jumps,last)
        rhs_pipe = (mean@offsets)*load - closure@th[:2*width] + robin*dh[:2*width]
        rhs_wall = -LAM*dh[2*width:] - S@th[2*width:] - known
        den = lu_solve(factor,np.r_[rhs_pipe,rhs_wall])
        jumps[j] = den-last
        last = den
        temperature = th + T@den
        wall = temperature[2*width:]
        qwall = -LAM*(dh+D@den)[2*width:]
        stage.advance(wall,dt)
        pipes = temperature[:2*width:width]
        base = weights@pipes
        energy = max(energy,abs(h@(base+load*offsets-pipes)-load))
        interface = max(interface,np.max(abs(qwall-S@wall-known)))
        if t in observed:
            fluid_base.append(base)
            flux.append(angles@qwall)
        if t in fields:
            plumes.append(stage.sample(X,Y))
    assert energy < 1e-9 and interface < 1e-8
    store('spectral',level,fluid_base,offsets,flux,plumes,energy=energy,interface=interface,
          edge=edges,projection=mismatches,orders=orders)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('level',choices=['fine','extra'])
    simulate(parser.parse_args().level)
