"""Analytical circular heat layers on nonuniform time panels."""
import numpy as np
from scipy.special import exp1
from numpy.polynomial.legendre import leggauss
from tdmultipole.layers import basis, _scaled_bessel


class History:
    def __init__(self,pipes,d,order,min_dt,horizon,count):
        self.width=w=2*order+1
        circles=[*pipes,(0.,0.,1.)]
        size=w*len(circles)
        # Interpolate the analytical primitive in log lag. The first two knots
        # are padding for the four-node local interpolation stencil.
        self.grid=np.linspace(np.log(min_dt)-.12,np.log(horizon)+.12,count)
        t=np.exp(self.grid)
        self.trace=np.zeros((count,size,size))
        self.deriv=np.zeros_like(self.trace)
        nodes,weights=leggauss(24)
        modes=np.repeat(np.arange(order+1),2)[1:]
        nq=max(72,8*(order+1))
        angles=np.arange(nq)*2*np.pi/nq
        F=basis(angles,order)
        normals=np.column_stack((np.cos(angles),np.sin(angles)))
        points=[np.array([x,y])+r*normals for x,y,r in circles]
        for i,(_,_,a) in enumerate(circles):
            ids=np.arange(i*w,(i+1)*w)
            roots=np.sqrt(t); prev=np.r_[0.,roots[:-1]]
            s=(roots+prev)[:,None]/2+(roots-prev)[:,None]*nodes/2
            arg=a*a/(2*d*s*s)
            integrand=_scaled_bessel(modes,arg[:,:,None])*a/(d*s[:,:,None])
            panel=np.einsum('tqm,q,t->tm',integrand,weights,(roots-prev)/2)
            self.trace[:,ids,ids]=np.cumsum(panel,axis=0)
            self.deriv[:,ids,ids]=(-_scaled_bessel(modes,a*a/(2*d*t[:,None]))+
                                   (1 if i==len(pipes) else -1))/(2*d)
            for j,(_,_,aj) in enumerate(circles):
                if i==j: continue
                delta=points[i][:,None]-points[j][None,:]
                rr=(delta**2).sum(axis=2)
                coeff=(delta*normals[:,None]).sum(axis=2)/rr
                src=F*(2*np.pi*aj/nq)
                block=(slice(i*w,(i+1)*w),slice(j*w,(j+1)*w))
                for n in range(0,count,24):
                    sel=slice(n,n+24)
                    arg=rr/(4*d*t[sel,None,None])
                    self.trace[(sel,*block)]=(F.T/nq@exp1(arg)@src)/(4*np.pi*d)
                    self.deriv[(sel,*block)]=-(F.T/nq@(np.exp(-arg)*coeff)@src)/(2*np.pi*d)

    def weights(self,lags):
        z=(np.log(lags)-self.grid[0])/(self.grid[1]-self.grid[0])
        i=np.floor(z).astype(int)
        u=z-i
        assert np.all(i>=1) and np.all(i+2<len(self.grid))
        return i,np.array([-u*(u-1)*(u-2)/6,(u+1)*(u-1)*(u-2)/2,
                            -(u+1)*u*(u-2)/2,(u+1)*u*(u-1)/6])

    def instant(self,dt):
        i,w=self.weights(np.array([dt]))
        return tuple(np.einsum('k,kij->ij',w[:,0],c[i[0]-1:i[0]+3]) for c in (self.trace,self.deriv))

    def past(self,t,starts,jumps,last_density):
        # Aggregate past density jumps at interpolation knots before applying
        # the primitive matrices. The new panel's density is assumed zero here.
        n=len(starts)
        if n==1:
            return (np.zeros_like(last_density),np.zeros_like(last_density))
        i,w=self.weights(t-starts)
        v=np.vstack((jumps[:n-1],-last_density))
        acc=np.zeros(self.trace.shape[:2])
        for offset,weight in enumerate(w):
            np.add.at(acc,i+offset-1,v*weight[:,None])
        return tuple(np.einsum('kij,kj->i',c,acc,optimize=False) for c in (self.trace,self.deriv))
