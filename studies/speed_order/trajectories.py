"""Independent FE reference for the two speed orders and homogeneous-wall flux."""
import argparse
import numpy as np
from scipy.sparse.linalg import splu
from matplotlib.tri import Triangulation
from settings import PIPES,BETA,DIFF,LAM,CHI,ANGLES,SNAPS,OBS,SWITCHES,LAGS,X,Y,OUT,grid,speed,ORDERS
from fem_reference import FiniteElements
from finite_elements import wall_operators


def store(kind,level,order,ret,flux,maps,**extra):
    assert len(ret)==len(OBS) and len(flux)==len(OBS) and len(maps)==len(SNAPS)
    np.savez_compressed(OUT/f'{kind}-{level}-{order}.npz',t=OBS,snap=SNAPS,
                        ret=ret,flux=flux,plume=maps,**extra)


def inherited_fe(fe,state,nw,recover,level):
    """Apply homogeneous Dirichlet evolution to the inherited ground field alone."""
    ground=np.unique(fe.ground_triangles)
    ids=ground[(ground>=nw)&(ground<fe.free)]
    m=fe.mass[ids][:,ids].tocsc()
    stiff=(fe.prescribed_stiffness+.5*fe.advection[0])[ids][:,ids]
    m_lu=splu(m)
    # L2 projection of the old field with new homogeneous boundary trace.
    u=state[ids]+m_lu.solve(fe.mass[ids,:nw]@state[:nw])
    dt=1/{'coarse':128,'fine':256,'extra':512}[level]
    lu=splu((m+.5*dt*stiff).tocsc()); rhs=m-.5*dt*stiff
    q=[]
    for j in range(round(1/dt)):
        if j==0:
            for _ in range(2): u=lu.solve(m@u)
        else: u=lu.solve(rhs@u)
        if (j+1)*dt in LAGS:
            v=np.zeros(fe.free); rate=np.zeros(fe.free)
            v[ids]=u; rate[ids]=m_lu.solve(-stiff@u)
            wall_flux=recover(v,.5,rate)
            q.append(np.interp(ANGLES,np.arange(nw)*2*np.pi/nw,wall_flux,period=2*np.pi))
    np.savez_compressed(OUT/f'transfer-fe-{level}.npz',t=LAGS,flux=q)


def fe_run(level):
    spacing,nw,nr,outer={'coarse':(.045,96,155,192.),'fine':(.028,160,250,224.),
                          'extra':(.019,224,350,240.)}[level]
    fe=FiniteElements(PIPES,LAM,DIFF,BETA,CHI,spacing=spacing,nwall=nw,nr=nr,outer=outer)
    tri=Triangulation(*fe.coordinates.T,triangles=fe.connectivity)
    cells=tri.get_trifinder()(X,Y)
    assert np.all(cells>=0)
    nodes=fe.connectivity[cells]; verts=fe.coordinates[nodes]
    jac=(verts[:,1:]-verts[:,0,None]).transpose(0,2,1)
    uv=np.linalg.solve(jac,(np.column_stack((X,Y))-verts[:,0])[:,:,None])[:,:,0]
    weights=np.column_stack((1-uv.sum(axis=1),uv))
    recover=wall_operators(fe,nw)
    mass=fe.mass; m_lu=splu(mass.tocsc())
    grout=fe.connectivity[:len(fe.connectivity)-len(fe.ground_triangles)]
    e1,e2=(fe.coordinates[grout[:,i]]-fe.coordinates[grout[:,0]] for i in (1,2))
    cap=LAM/DIFF*abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])/6
    grout_weights=np.bincount(grout.ravel(),weights=np.repeat(cap,3),minlength=fe.free)
    times=grid(level)
    for order in ORDERS:
        state=np.zeros(fe.free); ret=[fe.offsets[1]]; flux=[np.zeros(len(ANGLES))]; maps=[]; key=None; defect=0.
        for j,(a,t) in enumerate(zip(times[:-1],times[1:])):
            dt=t-a; p=speed(a,order)
            if (p,dt)!=key:
                key=p,dt; k=fe.base+p*fe.advection[0]
                lu=splu((mass+dt/2*k).tocsc()); right=mass-dt/2*k
            if j==0 or a in SWITCHES:
                for _ in range(2): state=lu.solve(mass@state+dt/2*fe.force)
            else: state=lu.solve(right@state+dt*fe.force)
            if t in OBS:
                ret.append(fe.weights@(fe.pipe_means@state)+fe.offsets[1])
                rate=m_lu.solve(fe.force-k@state); q=recover(state,p,rate)
                flux.append(np.interp(ANGLES,np.arange(nw)*2*np.pi/nw,q,period=2*np.pi))
                defect=max(defect,abs(1-grout_weights@rate-2*nw*np.sin(np.pi/nw)*q.mean()))
            if t in SNAPS: maps.append(np.sum(weights*state[nodes],axis=1))
            if t==5 and order=='low-first': inherited_fe(fe,state,nw,recover,level)
        assert defect<1e-7
        store('fe',level,order,ret,flux,maps,balance=defect,nodes=fe.nodes)
        print('FE',level,order,'done',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('level',choices=['coarse','fine','extra'])
    fe_run(ap.parse_args().level)
