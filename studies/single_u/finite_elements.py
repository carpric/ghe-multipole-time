"""Independent physical-temperature P1 FE trajectories and ground-side conormal."""
import argparse
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from matplotlib.tri import Triangulation
from case import PIPES, BETA, LAM, DIFF, CHI, SWITCH, ANGLES, SNAPS, OBS, EARLY, X, Y, OUT, grid, save
from fem_reference import FiniteElements


def wall_operators(fe, nw):
    # Only triangles in the exterior touching the interface contribute to a
    # ground residual tested by interface nodal hats.
    tri = fe.ground_triangles[np.any(fe.ground_triangles < nw,axis=1)]
    pts = fe.coordinates[tri]
    x,y = pts[:,:,0],pts[:,:,1]
    det = (x[:,1]-x[:,0])*(y[:,2]-y[:,0])-(x[:,2]-x[:,0])*(y[:,1]-y[:,0])
    grad = np.stack((np.roll(y,-1,axis=1)-np.roll(y,-2,axis=1),
                     np.roll(x,-2,axis=1)-np.roll(x,-1,axis=1)),axis=2)/det[:,None,None]
    area = abs(det)/2
    stream = y*(1-1/(x*x+y*y))
    stream[tri<nw]=0.
    ds = np.einsum('ti,tij->tj',stream,grad)
    vel = np.column_stack((ds[:,1],-ds[:,0]))
    adv = np.einsum('ti,tji->tj',vel,grad)
    def rows(local):
        ids = np.broadcast_to(tri[:,:,None],local.shape)
        js = np.broadcast_to(tri[:,None,:],local.shape)
        keep = ids<nw
        return sparse.coo_matrix((local[keep],(ids[keep],js[keep])),shape=(nw,fe.free)).tocsr()
    mass = rows((area/12)[:,None,None]*(1+np.eye(3)))
    stiff = rows(area[:,None,None]*np.einsum('tij,tkj->tik',grad,grad))
    adv = rows(area[:,None,None]*np.ones((1,3,1))*adv[:,None,:]/3)
    length = 2*np.sin(np.pi/nw)
    boundary = length*(4*np.eye(nw)+np.roll(np.eye(nw),1,axis=1)+np.roll(np.eye(nw),-1,axis=1))/6
    from scipy.linalg import cho_factor,cho_solve
    factor = cho_factor(boundary)
    def recover(state, speed, rate):
        return cho_solve(factor,mass@rate+stiff@state+speed*(adv@state))
    return recover


def run(level, outer_override=None, steady_flow=False, early=False):
    spacing,nw,nr,outer={'coarse':(.045,96,155,192.),'fine':(.028,160,250,224.),
                          'extra':(.019,224,350,240.)}[level]
    if outer_override:
        nr = round(nr*np.log(outer_override)/np.log(outer))
        outer=outer_override
    fe=FiniteElements(PIPES,LAM,DIFF,BETA,CHI,spacing=spacing,nwall=nw,nr=nr,outer=outer)
    tri=Triangulation(*fe.coordinates.T,triangles=fe.connectivity)
    cells=tri.get_trifinder()(X,Y)
    assert np.all(cells>=0)
    nodes=fe.connectivity[cells]
    verts=fe.coordinates[nodes]
    jac=(verts[:,1:]-verts[:,0,None]).transpose(0,2,1)
    uv=np.linalg.solve(jac,(np.column_stack((X,Y))-verts[:,0])[:,:,None])[:,:,0]
    weights=np.column_stack((1-uv.sum(axis=1),uv))
    flux_at=wall_operators(fe,nw)
    mass=fe.mass
    solve_rate=splu(mass.tocsc()).solve
    state=np.zeros(fe.free)
    grout_tri=fe.connectivity[:len(fe.connectivity)-len(fe.ground_triangles)]
    e1,e2=(fe.coordinates[grout_tri[:,i]]-fe.coordinates[grout_tri[:,0]] for i in (1,2))
    cap=LAM/DIFF*abs(e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])/6
    grout_weights=np.bincount(grout_tri.ravel(),weights=np.repeat(cap,3),minlength=fe.free)
    balance=0.
    fluids=[fe.offsets]; wall=[np.zeros(len(ANGLES))]; maps=[]
    def wall_values(v):
        return np.interp(ANGLES,np.arange(nw)*2*np.pi/nw,v,period=2*np.pi)
    print('FE',level,fe.nodes,fe.triangles,flush=True)
    times=grid(level) if not early else np.arange(32*{'coarse':1,'fine':2,'extra':4}[level]+1)/(1024*{'coarse':1,'fine':2,'extra':4}[level])
    observed=EARLY if early else OBS
    for j,(a,b) in enumerate(zip(times[:-1],times[1:])):
        dt=b-a
        speed=float(steady_flow or a>=SWITCH)
        if j==0 or (speed,dt)!=key:
            key=speed,dt
            k=fe.base+speed*fe.advection[0]
            lu=splu((mass+dt/2*k).tocsc())
            right=mass-dt/2*k
        if j==0 or (a==SWITCH and not steady_flow):
            for _ in range(2):
                state=lu.solve(mass@state+dt/2*fe.force)
        else:
            state=lu.solve(right@state+dt*fe.force)
        if b in observed:
            fluids.append(fe.weights@(fe.pipe_means@state)+fe.offsets)
            rate=solve_rate(fe.force-k@state)
            interface=flux_at(state,speed,rate)
            wall.append(wall_values(interface))
            balance=max(balance,abs(1-grout_weights@rate-2*nw*np.sin(np.pi/nw)*interface.mean()))
        if b in SNAPS:
            maps.append(np.sum(weights*state[nodes],axis=1))
    label='fe-'+level+(f'-R{outer:g}' if outer_override else '')+('-fixed' if steady_flow else '')
    if early:
        np.savez_compressed(OUT/(label+'-startup.npz'),time=EARLY,inlet_outlet=fluids,flux=wall,balance=balance)
    else:
        save(label,fluids,wall,maps,nodes=fe.nodes,elements=fe.triangles,outer=outer,balance=balance)
    assert balance<1e-7,balance


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('level',choices=('coarse','fine','extra'))
    ap.add_argument('--outer',type=float)
    ap.add_argument('--fixed',action='store_true')
    ap.add_argument('--early',action='store_true')
    args=ap.parse_args()
    run(args.level,args.outer,args.fixed,args.early)
