"""Half-line spectral evolution in physical time.

The driven conormal uses the real boundary measure. Away from the wall, the
same spectral jump is integrated on h=x+i(b+c*x). This avoids multiplying
roundoff in standing waves by the exponential downstream gauge.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.special import roots_legendre
from config import levels, basis
from studies.radial_measure.measure import OpenMode


def integrate_panels(edges, count):
    x, w = roots_legendre(count)
    half = np.diff(edges)[:, None]/2
    mid = (edges[:-1] + edges[1:])[:, None]/2
    return (mid + half*x).ravel(), (half*w).ravel()


def angular_system(order, angle, k):
    harmonics = basis(angle, order)
    modes = np.repeat(np.arange(order+1), 2)[1:]
    potential = 2*k*k*np.cos(2*angle)
    eigen, vectors = eigh(np.diag(modes**2) -
                          (harmonics.T*potential)@harmonics/len(angle))
    return eigen, vectors, harmonics@vectors


@lru_cache(maxsize=1)
def jost_library():
    # Keep the compiled library private to this process, also for parallel runs.
    directory=TemporaryDirectory()
    library=Path(directory.name)/'jost.so'
    source=Path(__file__).with_name('jost.cpp')
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(library)],check=True)
    lib=ctypes.CDLL(str(library))
    f=lib.profile
    f.argtypes=[ctypes.c_double]*4+[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    f.build_directory=directory
    return f

def radii(level):
    _,_,R,dr,_=levels[level]
    return np.r_[np.linspace(1,R,round((R-1)/dr)+1),np.arange(R+.25,140.01,.25)]

def projection_order(physical,r,pe,phi,level):
    """Select the angular order solely by continuity of physical temperature."""
    base=levels[level][1]
    ang=np.arange(physical.shape[1])*2*np.pi/physical.shape[1]
    gauge=np.exp((pe/2)*(r+1/r)[:,None]*np.cos(ang-phi))
    data=physical/gauge
    tol={'coarse':2e-6,'fine':2e-8,'extra':2e-10}[level]
    for n in range(base,45):
        F=basis(ang-phi,n)
        error=np.max(np.abs((data@F/len(ang))@F.T*gauge-physical))
        if error<tol: return n,error
    raise ArithmeticError(f'Unresolved angular transfer (error {error})')


class Spectrum:
    def __init__(self,pe,level,r,short,angular_order):
        order,_,R,dr,nq=levels[level]; self.n=angular_order; self.r=r; self.k=k=pe/2
        self.inside=r<=R; self.ro=r[self.inside]
        self.angle=np.arange(128)*2*np.pi/128
        self.eigen,self.vec,self.ang=angular_system(self.n,self.angle,k)
        self.lev=level
        # The contour passes above the subthreshold poles. Its integral
        # includes both the discrete modes and the continuous spectrum.
        slope=.15; height=k+(1.3 if short else .055)
        edges=np.r_[np.arange(0,1.501,.05),np.arange(1.75,4.01,.25),
                    np.arange(4.5,10.01,.5),np.arange(11.,21.),np.geomspace(20,80,13)[1:]]
        x,dx=integrate_panels(edges,nq)
        self.hc=x+1j*(height+slope*x); self.ec=k*k+self.hc**2
        self.wc=2/np.pi*dx*self.hc*(1+1j*slope)
        # Resolve direct wall quadrature, including the Pe=0 logarithmic edge.
        H={'coarse':320.,'fine':480.,'extra':640.}[level]
        self.cut=H
        hr,dhr=integrate_panels(np.r_[np.geomspace(1e-9,1.,19),np.arange(1.5,20.01,.5),
                                      np.geomspace(20.,H,22)[1:]],nq)
        self.profiles=[]; eta=[]; mass=[]; zs=[]
        lib=jost_library()
        for j,a in enumerate(self.eigen):
            if j and abs(a-self.eigen[j-1])<1.e-12:
                self.profiles.append(self.profiles[-1])
                eta.append(eta[-1]);mass.append(mass[-1]);zs.append(zs[-1])
                continue
            mode=OpenMode(k,max(0.,a) if pe==0 else a,order=28,matching=64)
            atoms=mode.poles(1e-9)
            rates=np.r_[k*k+hr**2,[e for _,e,_ in atoms],0.]
            small=2/np.pi*np.arctan(np.pi/(2*(np.log(2/1e-9)-np.euler_gamma))) if pe==0 and j==0 else 0.
            weights=np.r_[2*hr*dhr*np.array([0. if a>225 and v<.01 else mode.density(v) for v in hr])/(k*k+hr**2),
                          [w/e for _,e,w in atoms],small]
            eta.append(rates);mass.append(weights);zs.append(mode.steady())
            y=np.empty((len(self.hc),len(r)),complex)
            for i,h in enumerate(self.hc):
                if lib(k,a,h.real,h.imag,len(r),r.ctypes.data,y[i].ctypes.data):
                    raise ArithmeticError('Outgoing radial continuation failed')
            self.profiles.append(y)
        length=max(map(len,eta))
        self.eta=np.stack([np.pad(e,(0,length-len(e))) for e in eta])
        self.mass=np.stack([np.pad(v,(0,length-len(v))) for v in mass])
        self.z=np.array(zs)

class Interval:
    def __init__(self,spec,phi,grout_order,previous=None):
        self.s=spec; self.phi=phi
        self.age=0.; self.prev_dt=None
        ang=spec.angle
        wall=basis(ang+phi,grout_order)
        gauge=np.exp(2*spec.k*np.cos(ang))
        self.into=(spec.ang.T/gauge)@wall/len(ang)
        self.back=(wall.T*gauge)@spec.ang/len(ang)
        count=len(spec.eigen)
        self.old=np.zeros(count)
        self.real_memory=np.zeros_like(spec.eta)
        self.complex_memory=np.zeros((count,len(spec.ec)),complex)
        self.slope=np.zeros(count)
        self.initial=previous is not None
        self.wall_initial=np.zeros_like(self.complex_memory)
        self.green=[]
        if self.initial:
            old_physical,old_trace=previous
            # Inherited samples are tabulated on a fixed geographic angle grid.
            g=(old_physical*np.exp(-spec.k*(spec.ro+1/spec.ro)[:,None]*np.cos(ang-phi)))@(basis(ang-phi,spec.n)@spec.vec)/len(ang)
            self.old=self.into@old_trace
            self.real_memory[:]=self.old[:,None]
            self.complex_memory[:]=self.old[:,None]
            rr=spec.ro
            for j,Y in enumerate(spec.profiles):
                y=Y[:,:len(rr)]
                f=y*(g[:,j]*rr)
                # Integrate from the outer endpoint directly to avoid catastrophic
                # subtraction where the remaining tail of the initial heat is tiny.
                i=cumulative_simpson(f[:,::-1],x=-rr[::-1],axis=1,initial=0.)[:,::-1]
                self.wall_initial[j]=i[:,0]
                J=cumulative_simpson(i/(rr*y*y),x=rr,axis=1,initial=0.)
                self.green.append(np.column_stack((y*J,Y[:,len(rr):]*J[:,-1:])))
        self._cached=None

    def prepare(self,dt):
        s=self.s
        if dt!=self.prev_dt:
            self.decay=np.exp(-s.eta*dt)
            z=s.eta*dt
            self.panel=np.divide(-np.expm1(-z),z,out=np.ones_like(z),where=z!=0)
            self.tail=2/(np.pi*dt)*(1/s.cut-(2*s.k*s.k+(s.eigen-.25+s.k*s.k)/2)/(3*s.cut**3))
            self.gain=(s.mass*self.panel).sum(axis=1)+self.tail
            self.matrix=(self.back*(s.z+self.gain))@self.into
            self.complex_decay=np.exp(-s.ec*dt)
            self.complex_panel=-np.expm1(-s.ec*dt)/(s.ec*dt)
            self.prev_dt=dt
        past=(s.mass*self.decay*self.real_memory).sum(axis=1)-self.gain*self.old
        if self.initial:
            past-=np.imag(self.wall_initial@(s.wc*np.exp(-s.ec*(self.age+dt))))
        return self.matrix,self.back@past

    def advance(self,wall,dt):
        b=self.into@wall; delta=b-self.old
        self.real_memory=self.decay*self.real_memory+self.panel*delta[:,None]
        self.complex_memory=self.complex_decay*self.complex_memory+self.complex_panel*delta[:,None]
        self.slope=delta/dt
        self.old=b;self.age+=dt;self._cached=None

    def wall_flux_terms(self):
        """Separate the two contributions along one coupled wall history."""
        if self.prev_dt is None:
            raise ValueError("Advance a time panel before evaluating its flux.")
        s = self.s
        inherited = -np.imag(self.wall_initial @ (s.wc*np.exp(-s.ec*self.age)))
        driven = (s.z*self.old + (s.mass*self.real_memory).sum(axis=1)
                  + self.tail*self.slope*self.prev_dt)
        return self.back@inherited, self.back@driven

    def radial_scaled(self):
        if self._cached is None:
            s=self.s; rows=[]
            # After shifting the contour above i*k, static and instantaneous
            # slope lifts integrate to zero off wall. Removing them analytically
            # leaves an exponentially damped integrand on each completed panel.
            thermal=-s.wc*(self.complex_memory-self.slope[:,None]/s.ec)/s.ec
            heat=s.wc*np.exp(-s.ec*self.age)
            for j,y in enumerate(s.profiles):
                v=np.imag(thermal[j]@y)
                if self.initial: v+=np.imag(heat@self.green[j])
                v[0]=self.old[j]
                rows.append(v)
            self._cached=np.asarray(rows).T*np.exp(s.k*(s.r+1/s.r))[:,None]
        return self._cached

    def inherit(self,wall):
        s=self.s;r=s.ro; angle=s.angle-self.phi
        weighted=self.radial_scaled()[:len(r)]@(basis(angle,s.n)@s.vec).T
        return weighted*np.exp(s.k*(r+1/r)[:,None]*(np.cos(angle)-1)),wall.copy()

    def sample(self,x,y):
        s=self.s; rr=np.hypot(x,y); angle=np.arctan2(y,x)-self.phi
        # Interpolate the exponentially scaled radial function; the remaining
        # directional exponential is bounded by one for all probe locations.
        radial=CubicSpline(s.r,self.radial_scaled(),axis=0)(rr)
        return (radial*(basis(angle,s.n)@s.vec)).sum(axis=1)*np.exp(s.k*(rr+1/rr)*(np.cos(angle)-1))
