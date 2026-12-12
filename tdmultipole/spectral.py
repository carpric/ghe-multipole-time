"""Fixed-flow, separated wall map in log radius with exact modal time integration."""
import numpy as np
from scipy.linalg import eigh, solve
from numpy.polynomial.legendre import leggauss
from .layers import basis


class SpectralWall:
    def __init__(self, order, pe, dt, radius, radial_modes, constant=None, *, retain_fields=False):
        self.width, self.dt, self.pe = 2*order+1, dt, pe
        k = pe/2
        gorder = order + int(np.ceil(2*abs(pe))) + 6
        nangle = 8*(2*gorder+1)
        theta = np.arange(nangle)*2*np.pi/nangle
        phi, ground = basis(theta,order),basis(theta,gorder)
        m = np.repeat(np.arange(gorder+1),2)[1:]
        angular = np.diag(m*m) - (ground.T*(2*k*k*np.cos(2*theta)))@ground/nangle
        if constant is not None:
            angular = np.diag(m.astype(float)**2)
        eig, vec = eigh(angular)
        modes = ground@vec
        weight = np.exp(pe*np.cos(theta))
        self.into = (modes.T/weight)@phi/nangle
        self.back = (phi.T*weight)@modes/nangle

        length = np.log(radius)
        # Global sine trial functions and a linear unit wall lift.
        xi,q = leggauss(3*radial_modes+48)
        z = (1+xi)*length/2
        q *= length/2
        wave = np.arange(1,radial_modes+1)*np.pi/length
        self.field_basis = None
        if retain_fields:
            self.field_basis = (gorder, vec, length, wave, [], [])
        fields = np.column_stack((1-z/length,np.sin(z[:,None]*wave)))
        grad = np.column_stack((np.full_like(z,-1/length),wave*np.cos(z[:,None]*wave)))
        def gram(f,weight):
            return (f.T*weight)@f
        mass = gram(fields,q*np.exp(2*z))
        potential = 2*k*k*np.cosh(2*z) if constant is None else constant*k*k*np.exp(2*z)
        base = gram(grad,q)+gram(fields,q*potential)
        angular_mass = gram(fields,q)
        slopes,steady,decays,moments,lambdas = [],[],[],[],[]
        for a in eig:
            stiff = base+a*angular_mass
            lift = np.r_[1.,solve(stiff[1:,1:],-stiff[1:,0],assume_a='pos')]
            rates, rotation = eigh(stiff[1:,1:],mass[1:,1:])
            if retain_fields:
                self.field_basis[4].append(lift)
                self.field_basis[5].append(rotation)
            proj = rotation.T@(mass@lift)[1:]
            decay = np.exp(-dt*rates)
            slopes.append(lift@mass@lift - (proj**2)@decay)
            steady.append(lift@stiff@lift)
            moments.append(proj)
            lambdas.append(rates)
            decays.append(decay)
        self.rates,self.proj,self.decay=map(np.array,(lambdas,moments,decays))
        self.gain = np.array(slopes)/dt
        self.matrix = (self.back*(np.array(steady)+self.gain))@self.into
        self.increment = self.proj*(-np.expm1(-dt*self.rates))/(dt*self.rates)

    def initial(self):
        return np.zeros(len(self.into)),np.zeros_like(self.decay)

    def history_flux(self,state):
        old,y = state
        return self.back@(-self.gain*old-(self.proj*self.rates*self.decay*y).sum(axis=1))

    def advance(self,state,wall):
        old,y = state
        new = self.into@wall
        return new,self.decay*y-self.increment*(new-old)[:,None]

    def temperature(self, state, x, y):
        """Recover physical temperature from the separated state at exterior points."""
        if getattr(self, "field_basis", None) is None:
            raise ValueError("Construct the separated wall with retain_fields=True.")
        order, angular, length, wave, lifts, rotations = self.field_basis
        boundary, memory = state
        coefficients = np.asarray(lifts) * boundary[:, None]
        coefficients[:, 1:] += np.einsum("mij,mj->mi", rotations, memory)
        x, y = np.broadcast_arrays(x, y)
        radius = np.hypot(x, y).ravel()
        z = np.log(radius)
        if np.any(z < -1e-13) or np.any(z > length+1e-13):
            raise ValueError("Exterior evaluation requires points between the wall and outer radius.")
        angle = np.arctan2(y, x).ravel()
        values = np.empty_like(radius)
        for start in range(0, len(radius), 2048):
            cut = slice(start, start+2048)
            radial = np.column_stack((1-z[cut]/length, np.sin(z[cut, None]*wave)))
            angular_values = basis(angle[cut], order) @ angular
            transformed = np.sum((radial @ coefficients.T)*angular_values, axis=1)
            gauge = (self.pe/2)*(radius[cut]+1/radius[cut])*np.cos(angle[cut])
            values[cut] = np.exp(gauge)*transformed
        return values.reshape(x.shape)


class ConstantExterior(SpectralWall):
    """Continuous Weber spectrum of the exterior circle at positive constant reaction."""
    def __init__(self, order, pe, dt, nquad=240):
        from scipy.special import jv, yv, kve
        self.width,self.dt,self.pe=2*order+1,dt,pe
        a=1.6*(pe/2)**2
        if a<=0:
            raise ValueError("This static lifting requires a positive reaction.")
        extorder=order+int(np.ceil(2*abs(pe)))+6
        angle=np.arange(8*(2*extorder+1))*2*np.pi/(8*(2*extorder+1))
        phys,ext=basis(angle,order),basis(angle,extorder)
        weight=np.exp(pe*np.cos(angle))
        self.into=(ext.T/weight)@phys/len(angle)
        self.back=(phys.T*weight)@ext/len(angle)
        m=np.repeat(np.arange(extorder+1),2)[1:,None]
        root=np.sqrt(a)
        steady=(root*kve(m+1,root)/kve(m,root)-m).ravel()
        x,w=leggauss(nquad)
        xi=(1+x)/(1-x)
        self.decay=np.exp(-(xi**2+a)*dt)
        rates=xi**2+a
        norm=np.hypot(jv(m,xi),yv(m,xi))
        self.coefficients=(4/np.pi**2/norm**2)*xi/rates*((-np.expm1(-rates*dt))/(rates*dt))*w*2/(1-x)**2
        self.gain=self.coefficients.sum(axis=1)
        self.matrix=(self.back*(steady+self.gain))@self.into

    def initial(self):
        return np.zeros(len(self.into)),np.zeros_like(self.coefficients)

    def history_flux(self,state):
        old,memory=state
        return self.back@(-self.gain*old+(self.coefficients*self.decay*memory).sum(axis=1))

    def advance(self,state,wall):
        old,memory=state
        new=self.into@wall
        return new,self.decay*memory+(new-old)[:,None]
