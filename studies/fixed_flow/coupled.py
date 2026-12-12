"""Advance circular grout multipoles with the open radial spectral measure."""
from paths import RESULTS_ROOT
from pathlib import Path
import argparse
import sys
import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = ROOT
sys.path[:0] = [str(REF), str(ROOT/"studies/radial_measure")]
from tdmultipole import Circle, Layers, run
from tdmultipole.layers import basis
from tdmultipole.field import grout_temperatures
from tdmultipole.spectral import SpectralWall
from tdmultipole.circuit import LinearCircuit
from measure import OpenMode

OUT = (RESULTS_ROOT/HERE.name)


class OpenWall(SpectralWall):
    def __init__(self, order, pe, dt, cutoff):
        self.width, self.pe, self.dt = 2*order+1, pe, dt
        self.k = k = pe/2
        self.order = order+int(np.ceil(pe))+4
        theta = np.arange(384)*2*np.pi/384
        ext, grout = basis(theta,self.order),basis(theta,order)
        harmonics = np.repeat(np.arange(self.order+1),2)[1:]
        angular = np.diag(harmonics**2)-(ext.T*(2*k*k*np.cos(2*theta)))@ext/len(theta)
        self.a, self.vec = eigh(angular)
        A = ext@self.vec
        gauge = np.exp(pe*np.cos(theta))
        self.into = (A.T/gauge)@grout/len(theta)
        self.back = (grout.T*gauge)@A/len(theta)
        nodes, weights = roots_legendre(10)
        edges = np.r_[np.geomspace(1.e-8,2.,17),np.arange(4.,cutoff+1,2.)]
        h = ((edges[:-1,None]+edges[1:,None])/2 + np.diff(edges)[:,None]*nodes/2).ravel()
        dh = (np.diff(edges)[:,None]*weights/2).ravel()
        self.parts = []
        for a in self.a:
            mode = OpenMode(k,a,order=28,matching=64)
            atoms = mode.poles(1e-8)
            eta = np.r_[[p[1] for p in atoms],k*k+h*h]
            rho = np.array([mode.density(x) for x in h])
            step = np.r_[[p[2]/p[1] for p in atoms],2*h*dh*rho/(k*k+h*h)]
            panel = step*(-np.expm1(-eta*dt))/(eta*dt)
            # First two local high-frequency terms of the integrated wall kernel.
            V = a-.25+k*k
            tail = 2/(np.pi*dt)*(1/cutoff-(2*k*k+V/2)/(3*cutoff**3))
            self.parts.append((eta,panel,tail,mode.steady()))
        size=max(len(p[0]) for p in self.parts)
        self.decay=np.zeros((len(self.a),size))
        self.panel=np.zeros_like(self.decay)
        gain=[]; steady=[]
        for i,(eta,panel,tail,z0) in enumerate(self.parts):
            self.decay[i,:len(eta)]=np.exp(-eta*dt)
            self.panel[i,:len(eta)]=panel
            gain.append(panel.sum()+tail); steady.append(z0)
        self.gain=np.array(gain)
        self.matrix=(self.back*(self.gain+steady))@self.into

    def initial(self):
        return np.zeros(len(self.a)),np.zeros_like(self.decay)

    def history_flux(self,state):
        old,memory=state
        return self.back@((self.panel*self.decay*memory).sum(axis=1)-self.gain*old)

    def advance(self,state,wall):
        old,memory=state
        new=self.into@wall
        return new,self.decay*memory+(new-old)[:,None]

    def ground_field(self,state,x,y):
        """Project the same radial spectrum from the wall to solid points."""
        rad=np.hypot(x,y)
        r=np.linspace(1.,max(1.01,rad.max()),180)
        k=self.k
        b,mem=state
        Am=basis(np.arctan2(y,x),self.order)@self.vec
        projected=np.zeros_like(rad)
        for i,(a,(eta,panel,_,_)) in enumerate(zip(self.a,self.parts)):
            # The open eigenfunction at zero energy sets the static lifting.
            rmax=r[-1]
            v,dr=OpenMode(k/rmax,a,order=28,matching=64).wall(k*rmax,False)
            def static(z,u):
                return u[1],(a+k*k*(np.exp(2*z)+np.exp(-2*z)))*u[0]
            sol=solve_ivp(static,(np.log(rmax),0),(1.,(dr/v).real),
                          t_eval=np.log(r[::-1]),method='DOP853',rtol=2e-11,atol=2e-12)
            if not sol.success:
                raise RuntimeError(sol.message)
            H=sol.y[0,::-1]/sol.y[0,-1]
            def regular(z,u):
                f,g=np.split(u,2)
                return np.r_[g,(a+k*k*np.exp(-2*z)+(k*k-eta)*np.exp(2*z))*f]
            iv=np.r_[np.zeros(len(eta)),np.ones(len(eta))]
            sol=solve_ivp(regular,(0,np.log(rmax)),iv,t_eval=np.log(r),
                          method='DOP853',rtol=3e-10,atol=2e-11)
            if not sol.success: raise RuntimeError(sol.message)
            # phi_eta(1)=0, phi_eta'(1)=1. The endpoint correction to the
            # conormal is a wall term, and is not added to this temperature.
            U=H*b[i]-(panel*mem[i,:len(eta)])@sol.y[:len(eta)]
            projected+=Am[:,i]*CubicSpline(r,U)(rad)
        return np.exp(k*(rad+1/rad)*x/rad)*projected


def simulate(case,pe,level,window,field):
    four=case=="parallel"
    if four:
        geom=[(-.54,-.22,.15),(-.35,.47,.13),(.52,.25,.17),(.33,-.51,.12)]
        beta=[.12,.18,.14,.16]; d,lam,chi=.85,.7,.12
    else:
        geom=[(-.52,-.18,.19),(.29,.41,.13)]
        beta=[.16,.21]; d,lam,chi=.65,1.25,.1
    long=window=="long"
    rate=(4 if level=="fine" else 2) if long else (128 if level=="fine" else 64)
    order,cutoff=(8,96) if level=="fine" else (6,64)
    steps=(100 if long else 4)*rate
    layers=Layers([Circle(*row) for row in geom],d,order,1/rate,steps)
    ground=OpenWall(order,pe,1/rate,cutoff)
    forcing=np.ones(steps)
    if four:
        circuit=LinearCircuit.parallel([[0,2],[1,3]],[.35,.65],chi)
        forcing=np.column_stack((forcing,np.zeros((steps,3))))
        kw=dict(circuit=circuit)
    else:
        kw=dict(circuit_drop=chi)
    out=run(layers,lam,beta,forcing,ground=ground,velocities=np.tile([pe,0.],(steps,1)),
            snapshot_steps=(steps,),retain_densities=field,**kw)
    key=f"{case}-pe{pe:g}-{level}-{window}"
    Q=out.pipe_heat
    assert np.max(abs(Q.sum(axis=1)-1.))<2e-12
    np.savez_compressed(OUT/(key+".npz"),t=out.time,F=out.fluid,Q=Q,wall=out.wall_modes[:,0])
    if field:
        axis=np.linspace(-3,3,121)
        X,Y=np.meshgrid(axis,axis)
        ext=np.hypot(X,Y)>=1.
        grout=~ext
        for cx,cy,rr in geom: grout &= np.hypot(X-cx,Y-cy)>=rr
        T=np.full_like(X,np.nan)
        T[ext]=ground.ground_field(out.snapshots[steps],X[ext],Y[ext])
        T[grout]=grout_temperatures(layers,d,out.densities[None],X[grout],Y[grout])[0]
        np.savez_compressed(OUT/(key+"-field.npz"),axis=axis,T=T,ground=ext,grout=grout)
    # The solver caches the transposed panel matrices by identity.
    from tdmultipole import solver
    if hasattr(solver, "_FLAT"):
        solver._FLAT.clear()
    print(key, "supply at endpoint",out.fluid[-1,0],flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--case",choices=("single","parallel"),required=True)
    ap.add_argument("--pe",type=float,required=True)
    ap.add_argument("--level",choices=("fine","coarse"),required=True)
    ap.add_argument("--window",choices=("early","long"),default="early")
    ap.add_argument("--field",action="store_true")
    args=ap.parse_args()
    simulate(args.case,args.pe,args.level,args.window,args.field)
