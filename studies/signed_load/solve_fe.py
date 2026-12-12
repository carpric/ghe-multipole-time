"""Independent P1 time march with signed pipe forcing and ground-side wall flux."""
import argparse

import numpy as np
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import splu

from schedule import (ANGLES, BETA, CHI, DIFF, LAM, PIPES, X, Y, FLOW, LOAD,
                      CHECKS, OBS, active, times, store)
from fem_reference import FiniteElements
from finite_elements import wall_operators


def simulate(level):
    spacing,nw,nr,outer = {'fine':(.028,160,250,224.),'extra':(.019,224,350,240.)}[level]
    fe = FiniteElements(PIPES,LAM,DIFF,BETA,CHI,spacing=spacing,nwall=nw,nr=nr,outer=outer)
    tri = Triangulation(*fe.coordinates.T,triangles=fe.connectivity)
    cells = tri.get_trifinder()(X,Y)
    assert np.all(cells>=0)
    nodes = fe.connectivity[cells]
    verts = fe.coordinates[nodes]
    jac = (verts[:,1:]-verts[:,0,None]).transpose(0,2,1)
    uv = np.linalg.solve(jac,(np.column_stack((X,Y))-verts[:,0])[:,:,None])[:,:,0]
    weights = np.column_stack((1-uv.sum(axis=1),uv))
    recover = wall_operators(fe,nw)
    grout = fe.connectivity[:len(fe.connectivity)-len(fe.ground_triangles)]
    e1,e2 = (fe.coordinates[grout[:,i]]-fe.coordinates[grout[:,0]] for i in (1,2))
    capacity = (LAM/DIFF)*abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])/6
    heat_weights = np.bincount(grout.ravel(),weights=np.repeat(capacity,3),minlength=fe.free)
    mass = fe.mass
    solve_rate = splu(mass.tocsc()).solve
    grid = times(level)
    state = np.zeros(fe.free)
    base,flux,plumes = [0.], [np.zeros(len(ANGLES))], []
    defect, key = 0., None
    observed, fields = set(OBS),set(CHECKS)
    print(f'{level}: {fe.nodes} FE nodes, {len(grid)-1} time panels',flush=True)
    for a,t in zip(grid[:-1],grid[1:]):
        dt = t-a
        pe,phi = active(FLOW,a)
        vx = pe*np.cos(phi)
        assert abs(pe*np.sin(phi)) < 1e-12
        load = active(LOAD,a)
        if key != (vx,dt):
            key = vx,dt
            k = fe.base+vx*fe.advection[0]
            step = splu((mass+dt/2*k).tocsc()).solve
            right = mass-dt/2*k
        if a in FLOW or a in LOAD:
            for _ in range(2):
                state = step(mass@state + (dt/2*load)*fe.force)
        else:
            state = step(right@state + (dt*load)*fe.force)
        if t in observed:
            base.append(fe.weights@(fe.pipe_means@state))
            rate = solve_rate(load*fe.force-k@state)
            qwall = recover(state,vx,rate)
            flux.append(np.interp(ANGLES,np.arange(nw)*2*np.pi/nw,qwall,period=2*np.pi))
            defect = max(defect,abs(load-heat_weights@rate-2*nw*np.sin(np.pi/nw)*qwall.mean()))
        if t in fields:
            plumes.append(np.sum(weights*state[nodes],axis=1))
    assert defect < 1e-7
    store('fe',level,base,fe.offsets,flux,plumes,energy=defect,nodes=fe.nodes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('level',choices=['fine','extra'])
    simulate(parser.parse_args().level)
