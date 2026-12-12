"""A change of parallel branch flow split at fixed total capacity rate and line load."""
import argparse
import sys
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import splu
from coupled import REF,OUT,Circle,Layers,OpenWall,LinearCircuit
from tdmultipole.solver import _history
sys.path.insert(0,str(REF/"verification"))
from fem_reference import FiniteElements

PIPES=[(-.54,-.22,.15),(-.35,.47,.13),(.52,.25,.17),(.33,-.51,.12)]
BETA=np.array([.12,.18,.14,.16])
PAIRS=np.array([[0,2],[1,3]])
CHI=.12
LAM=.7
DIFF=.85


def fractions(n,rate,control):
    return np.array([.65,.35]) if control or n>=rate else np.array([.35,.65])


def stow(key,data,rate):
    F,Q,W=np.asarray(data)[:,:4],np.asarray(data)[:,4:8],np.asarray(data)[:,8]
    np.testing.assert_allclose(Q.sum(axis=1),1,rtol=0,atol=2e-12)
    np.savez_compressed(OUT/(key+".npz"),t=np.arange(1,len(F)+1)/rate,F=F,Q=Q,wall=W)


def direct(level):
    rate,order,cut=(128,8,96) if level=="fine" else (64,6,64)
    dt=1/rate; count=4*rate
    l=Layers([Circle(*row) for row in PIPES],DIFF,order,dt,count)
    g=OpenWall(order,2.,dt,cut)
    w=l.width; n=4*w
    T,D=l.trace[0],l.deriv[0]
    B=np.zeros((n,4)); B[::w]=np.eye(4)
    h=2*np.pi*LAM*np.array([p[2] for p in PIPES])/BETA
    beta=np.repeat(BETA,w)
    for control in (False,True):
        forms={}; data=[]
        density=np.empty((count,5*w)); state=g.initial()
        for j in range(count):
            f=fractions(j,rate,control); key=f[0]
            if key not in forms:
                circuit=LinearCircuit.parallel(PAIRS,f,CHI)
                feed,driving=circuit.eliminate(h,np.array([[1.,0.,0.,0.]]))
                P=np.eye(n)-B@feed@B.T
                lhs=np.vstack((P@T[:n]-beta[:,None]*D[:n], LAM*D[n:]+g.matrix@T[n:]))
                forms[key]=(lu_factor(lhs),feed,driving[0],P)
            fac,feed,drive,P=forms[key]
            t=_history(l.trace,density,j); d=_history(l.deriv,density,j)
            rhs=np.r_[B@drive-P@t[:n]+beta*d[:n],
                      -LAM*d[n:]-g.matrix@t[n:]-g.history_flux(state)]
            density[j]=lu_solve(fac,rhs)
            temp=t+T@density[j]
            F=drive+feed@temp[:n:w]
            Q=h*(F-temp[:n:w])
            state=g.advance(state,temp[n:])
            data.append(np.r_[F,Q,temp[n]])
        stow(f"switch-{level}-"+("constant" if control else "spectral"),data,rate)


def fe(level, control=False):
    rate,spacing,nw,nr,R=(128,.03,128,128,64.) if level=="fine" else (64,.05,80,80,48.)
    dt=1/rate
    mesh=FiniteElements(PIPES,LAM,DIFF,BETA,None,spacing=spacing,nwall=nw,nr=nr,outer=R)
    means=sparse.csr_matrix(mesh.pipe_means); h=mesh.conductances
    loads=sparse.csr_matrix(mesh.port_columns)
    mass=mesh.mass/dt
    forms={}; state=np.zeros(mesh.free); data=[]
    for j in range(4*rate):
        f=fractions(j,rate,control)
        def fluids(W,power):
            # Independently eliminate the branch powers from a common supply.
            H=h[PAIRS].sum(axis=1)
            T=(h[PAIRS]*W[PAIRS]).sum(axis=1)/H
            G=H/(1+h[PAIRS[:,1]]*CHI/f)
            S=(power+G@T)/G.sum()
            F=np.full(4,S)
            F[PAIRS[:,1]]-=CHI*G*(S-T)/f
            return F
        if f[0] not in forms:
            feed=np.column_stack([fluids(e,0.) for e in np.eye(4)])
            drive=loads@fluids(np.zeros(4),1.)
            K=mesh.prescribed_stiffness+2*mesh.advection[0]-loads@sparse.csr_matrix(feed)@means
            forms[f[0]]=splu((mass+.5*K).tocsc()),mass-.5*K,drive
        lu,right,drive=forms[f[0]]
        if j == 0 or (j == rate and not control):
            for _ in range(2): state=lu.solve(mass@state+.5*drive)
        else: state=lu.solve(right@state+drive)
        W=means@state; F=fluids(W,1.)
        data.append(np.r_[F,h*(F-W),mesh.wall_weights@state])
    suffix = "fe-constant" if control else "fe"
    stow(f"switch-{level}-{suffix}",data,rate)
    print(level,mesh.nodes,mesh.triangles,flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("method",choices=["fe","fe-constant","direct"])
    args=arg.parse_args()
    for level in ("coarse","fine"):
        if args.method == "direct":
            direct(level)
        else:
            fe(level, control=args.method == "fe-constant")
