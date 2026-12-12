"""Unbounded exterior in physical temperature: Fourier–Laguerre weak evolution."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import eval_laguerre, roots_laguerre
from tdmultipole.layers import basis


class HalfLine:
    def __init__(self, radial, angular, wall_width, scale):
        self.radial,self.angular,self.scale=radial,angular,scale
        x,w=roots_laguerre(2*radial+24)
        r=1+x/scale
        pol=eval_laguerre(np.arange(radial+1)[:,None],x)*np.sqrt(w)
        B=np.vstack((pol[0],pol[:-1]-pol[1:]))
        dr=scale/2*np.vstack((-pol[0],pol[:-1]+pol[1:]))
        def form(left,coef,right):
            v=(left*coef)@right.T/scale
            v[np.abs(v)<2e-12]=0
            return sparse.csr_matrix(v)
        width=2*angular+1
        eye=sparse.eye(width)
        az=np.arange(width*4)*2*np.pi/(width*4)
        F=basis(az,angular)
        dF=np.zeros_like(F)
        modes=np.arange(1,angular+1)
        dF[:,1::2]=-modes*F[:,2::2]
        dF[:,2::2]=modes*F[:,1::2]
        def angles(coef,trial):
            val=(F.T*coef)@trial/len(F)
            val[abs(val)<1e-12]=0
            return sparse.csr_matrix(val)
        self.mass=sparse.kron(eye,form(B,r,B),format='csr')
        ns=np.repeat(np.arange(angular+1),2)[1:]
        self.stiff=(sparse.kron(eye,form(dr,r,dr))+
                    sparse.kron(sparse.diags(ns.astype(float)**2),form(B,1/r,B))).tocsr()
        adv=(sparse.kron(angles(np.cos(az),F),form(B,r-1/r,dr))-
             sparse.kron(angles(np.sin(az),dF),form(B,1+1/r**2,B))).tocsr()
        self.drift=(adv-adv.T)*.5
        boundary=np.arange(width)*(radial+1)
        self.wall=boundary[:wall_width]
        self.free=np.flatnonzero(~np.isin(np.arange(self.mass.shape[0]),boundary))
        self.state=np.zeros(self.mass.shape[0])
        self.previous=self.state.copy()
        self.key=None

    def prepare(self,dt,prevdt,speed,restart):
        ratio=dt/prevdt
        if restart:
            a,b,c=1.,1.,0.
        else:
            a,b,c=(1+2*ratio)/(1+ratio),1+ratio,-ratio**2/(1+ratio)
        key=(dt,a,speed)
        new=key!=self.key
        if new:
            self.key=key
            mat=self.mass*(a/dt)+self.stiff+speed*self.drift
            wall,free=self.wall,self.free
            self.factor=splu(mat[free][:,free].tocsc())
            cross=mat[free][:,wall].toarray()
            self.coupling=self.factor.solve(cross)
            self.edge=mat[wall][:,free]
            self.schur=mat[wall][:,wall].toarray()-self.edge@self.coupling
        rhs=self.mass@((b*self.state+c*self.previous)/dt)
        self.predicted=self.factor.solve(rhs[self.free])
        return self.schur,self.edge@self.predicted-rhs[self.wall],new

    def advance(self,wall):
        self.previous,self.state=self.state,self.previous
        self.state[self.wall]=wall
        self.state[self.free]=self.predicted-self.coupling@wall

    def probe(self,x,y):
        z=self.scale*(np.hypot(x,y)-1.)
        radial=eval_laguerre(np.arange(self.radial+1)[:,None],z)*np.exp(-z/2)
        radial=np.vstack((radial[0],radial[:-1]-radial[1:]))
        angular=basis(np.arctan2(y,x),self.angular)
        return (angular*(self.state.reshape(2*self.angular+1,-1)@radial).T).sum(axis=1)
