"""Independent P1 reference for a prescribed groundwater velocity history."""
import argparse
import numpy as np
from scipy.sparse.linalg import splu
from matplotlib.tri import Triangulation
from design import UNEQUAL,PIPES,BETA,DIFF,LAM,CHI,ANGLES,SNAPS,OBS,SWITCHES,X,Y,OUT,grid,forcing,CASES
from scipy.linalg import cho_factor, cho_solve
from fem_reference import FiniteElements
from finite_elements import wall_operators


def fe_run(level,*,exchanger=UNEQUAL,orders=None,velocity=None,destination=None,
           probes=(X,Y),switches=SWITCHES,folder=OUT,sampling=None,continuous_x=None):
    x,y=probes
    pipes,beta,diff,lam,chi=exchanger
    orders = CASES if orders is None else orders
    velocity = forcing if velocity is None else velocity
    spacing,nw,nr,outer={'coarse':(.045,96,155,192.),'fine':(.028,160,250,224.),
                          'extra':(.019,224,350,240.)}[level]
    fe=FiniteElements(pipes,lam,diff,beta,chi,spacing=spacing,nwall=nw,nr=nr,outer=outer)
    tri=Triangulation(*fe.coordinates.T,triangles=fe.connectivity)
    cells=tri.get_trifinder()(x,y)
    assert np.all(cells>=0)
    nodes=fe.connectivity[cells]; verts=fe.coordinates[nodes]
    jac=(verts[:,1:]-verts[:,0,None]).transpose(0,2,1)
    uv=np.linalg.solve(jac,(np.column_stack((x,y))-verts[:,0])[:,:,None])[:,:,0]
    weights=np.column_stack((1-uv.sum(axis=1),uv))
    recover=wall_operators(fe,nw)
    edge=2*np.sin(np.pi/nw)
    eye=np.eye(nw)
    boundary=cho_factor(edge*(4*eye+np.roll(eye,1,axis=1)+np.roll(eye,-1,axis=1))/6)
    north=fe.advection[1][:nw,:]
    mass=fe.mass; m_lu=splu(mass.tocsc())
    grout=fe.connectivity[:len(fe.connectivity)-len(fe.ground_triangles)]
    e1,e2=(fe.coordinates[grout[:,i]]-fe.coordinates[grout[:,0]] for i in (1,2))
    cap=lam/diff*abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])/6
    grout_weights=np.bincount(grout.ravel(),weights=np.repeat(cap,3),minlength=fe.free)
    times,obs,snaps = (grid(level),OBS,SNAPS) if sampling is None else sampling
    for order in orders:
        state=np.zeros(fe.free); ret=[fe.offsets[1]]; flux=[np.zeros(len(ANGLES))]; maps=[]; key=None; defect=0.
        for j,(a,t) in enumerate(zip(times[:-1],times[1:])):
            dt=t-a
            if continuous_x is None:
                p,phi=velocity(a,order)
                px,py=p*np.cos(phi),p*np.sin(phi)
                if abs(py)<1.e-14: py=0.
            else:
                # Continuous east/west motion uses the physical law at the panel midpoint.
                px,py=continuous_x((a+t)*.5),0.
            if (px,py,dt)!=key:
                key=px,py,dt; k=fe.base+px*fe.advection[0]+py*fe.advection[1]
                lu=splu((mass+dt/2*k).tocsc()); right=mass-dt/2*k
            if j==0 or a in switches:
                for _ in range(2): state=lu.solve(mass@state+dt/2*fe.force)
            else: state=lu.solve(right@state+dt*fe.force)
            if t in obs:
                ret.append(fe.weights@(fe.pipe_means@state)+fe.offsets[1])
                # At a scheduled jump the observation belongs to the completed panel.
                vx = continuous_x(t) if continuous_x is not None and t not in switches else px
                rhs = fe.force-k@state
                if vx != px:
                    rhs -= (vx-px)*(fe.advection[0]@state)
                rate=m_lu.solve(rhs)
                q=recover(state,vx,rate)
                if py: q+=cho_solve(boundary,py*(north@state))
                flux.append(np.interp(ANGLES,np.arange(nw)*2*np.pi/nw,q,period=2*np.pi))
                defect=max(defect,abs(1-grout_weights@rate-2*nw*np.sin(np.pi/nw)*q.mean()))
            if t in snaps: maps.append(np.sum(weights*state[nodes],axis=1))
        assert defect<1e-7
        assert len(ret)==len(obs) and len(flux)==len(obs) and len(maps)==len(snaps)
        if destination is None:
            np.savez_compressed(folder/f'fe-{level}-{order}.npz',t=obs,snap=snaps,
                                ret=ret,flux=flux,plume=maps,balance=defect,nodes=fe.nodes)
        else:
            np.savez_compressed(destination/f'fe-{order}.npz',t=obs,ret=ret,balance=defect,nodes=fe.nodes)
        print('FE',level,order,'done',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('level',choices=['coarse','fine','extra'])
    ap.add_argument("--cases", nargs="+", choices=tuple(CASES))
    args=ap.parse_args()
    fe_run(args.level,orders=args.cases)
