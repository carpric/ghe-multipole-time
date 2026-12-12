"""Compare the independently evaluated measure with compactified Laplace collocation."""
from paths import RESULTS_ROOT
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.special import kve, mathieu_a, mathieu_b

from measure import OpenMode, WallResponse

HERE = Path(__file__).resolve().parent
OUT = (RESULTS_ROOT/HERE.name)
TIMES = np.array([.01,.03,.1,.3,1.,3.,10.,30.,100.])
PULSE_TIMES = np.array([1.01,1.1,1.5,2.,4.,11.,31.,100.])
MODES = [(0,"ce",0),(0,"ce",2),(.5,"ce",0),(2,"ce",0),(2,"se",1),
         (4,"ce",0),(4,"ce",2),(6,"ce",0),(6,"se",2)]
FINE = dict(hmin=1e-10,hmax=140.,nodes=18)
COARSE = dict(hmin=1e-7,hmax=90.,nodes=9)


def save(name, rows):
    with (OUT/(name+".csv")).open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def laplace_mode(k, a, n):
    x,d = compact_grid(n)
    op = x[:,None]**2*(d@d)+2*x[:,None]*d+np.diag(.25-k*k*x*x-a)
    def impedance(s):
        p = np.sqrt(s+k*k)
        if k==0:
            m = round(np.sqrt(a))
            return -m+p*kve(m+1,p)/kve(m,p)
        mat = op+2*p*d
        v = np.linalg.solve(mat[:-1,:-1],-mat[:-1,-1])
        return p+.5+d[-1,-1]+d[-1,:-1]@v
    return impedance


def invert(impedance,t,method):
    if method=="euler":
        shifts,weights = euler_nodes(t,A=23.,n=33,m=33)
        coeff = weights[0]/shifts[0]
        return np.real(np.einsum("i,i...->...",coeff,[impedance(s) for s in shifts[0]]))
    n = 22
    theta = np.pi*np.arange(1,n)/n
    scale = 2*n/(5*t)
    cot = 1/np.tan(theta)
    shifts = np.r_[scale,scale*theta*(cot+1j)]
    coeff = scale/n*np.exp(shifts*t)/shifts*np.r_[.5,1+1j*(theta*(1+cot*cot)-cot)]
    return np.real(np.einsum("i,i...->...",coeff,[impedance(s) for s in shifts]))


def modal_tests():
    rows,atoms,density,refinements = [],[],[],[]
    for pe,parity,m in MODES:
        k = pe/2
        a = float((mathieu_a if parity=="ce" else mathieu_b)(m,-k*k))
        fine = WallResponse(OpenMode(k,a,order=28,matching=64),**FINE)
        coarse = WallResponse(OpenMode(k,a,order=18,matching=36),**COARSE)
        name = f"{parity}{m}"
        for j,(h,eta,mass) in enumerate(fine.poles,1):
            atoms.append(dict(pe=pe,mode=name,index=j,kappa=h,threshold_gap=h*h,rate=eta,
                              boundary_mass=mass,lifting_mass=mass/eta**2,step_weight=mass/eta))
        for h,eta,rho in zip(fine.h,fine.eta,fine.rho):
            density.append(dict(pe=pe,mode=name,h=h,rate=eta,boundary_density=rho,
                                step_density=rho/eta,lifting_density=rho/eta**2))
        lo,hi = (laplace_mode(k,a,n) for n in (64,88))
        @lru_cache(None)
        def references(t):
            return np.array([invert(hi,t,"talbot"),invert(hi,t,"euler"),invert(lo,t,"talbot")])
        for history,times in [("step",TIMES),("pulse",PULSE_TIMES)]:
            for t in times:
                act = fine.step(t) if history=="step" else fine.pulse(t,1.)
                low = coarse.step(t) if history=="step" else coarse.pulse(t,1.)
                refs = references(t) if history=="step" else references(t)-references(t-1.)
                qs,qa,qc = fine.step_parts(t)
                if history=="pulse":
                    qa = sum(w/eta*np.expm1(-eta)*np.exp(-eta*(t-1)) for _,eta,w in fine.poles)
                    qs,qc = 0.,act-qa
                rows.append(dict(pe=pe,mode=name,history=history,tau=t,steady_part=qs,atom_part=qa,
                            continuum_part=qc,spectral=act,talbot=refs[0],euler=refs[1],
                            abs_error=abs(act-refs[0]),reference_inversion_spread=abs(refs[0]-refs[1]),
                            reference_radial_spread=abs(refs[0]-refs[2]),spectral_refinement=abs(act-low)))
        refinements.append(dict(pe=pe,mode=name,coarse_poles=len(coarse.poles),fine_poles=len(fine.poles),
                                angular_eigenvalue=a,steady=fine.steady))
    for name,table in [('modal',rows),('atoms',atoms),('density',density),('refinement',refinements)]:
        save(name,table)
    return rows


def physical_tests():
    pe,k = 2.,1.
    angles = np.arange(256)*2*np.pi/256
    basis = np.cos(angles[:,None]*np.arange(26))
    basis[:,1:] *= np.sqrt(2)
    a,vec = eigh(np.diag(np.arange(26.)**2)-2*k*k*basis.T@(np.cos(2*angles)[:,None]*basis)/len(angles))
    modes = basis@vec[:,:15]
    gauge = np.exp(pe*np.cos(angles))
    bb = (1/gauge)@modes/len(angles)
    responses = [WallResponse(OpenMode(k,val,order=28,matching=64),**FINE) for val in a[:15]]
    ext = Exterior(pe,np.arange(-15,16),64,9)
    def coefficients(s):
        # Mirror symmetry gives identical positive/negative Fourier coefficients.
        return ext.response(s,False)[0][15:,15]
    fourier = np.cos(angles[:,None]*np.arange(16))*np.r_[1,np.full(15,2)]
    rows,profiles = [],[]
    for t in TIMES:
        values = bb*np.array([mode.step(t) for mode in responses])
        field = gauge*(modes@values)
        ref = fourier@invert(coefficients,t,"talbot")
        lower = gauge*(modes[:,:12]@values[:12])
        diff = field-ref
        rows.append(dict(tau=t,spectral_mean=field.mean(),laplace_mean=ref.mean(),
                         relative_wall_L2=np.linalg.norm(diff)/np.linalg.norm(ref),
                         max_abs_wall_error=max(abs(diff)),angular_refinement=max(abs(field-lower))))
        for theta,computed,expected in zip(angles,field,ref):
            profiles.append(dict(tau=t,angle_rad=theta,spectral=computed,laplace=expected))
    save("physical_wall",rows)
    save("profiles",profiles)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--laplace-root",type=Path,default=HERE.parents[1]/"verification/laplace")
    args=p.parse_args()
    sys.path.insert(0,str(args.laplace_root.resolve()))
    from model.boundary import compact_grid, Exterior
    from model.quadrature import nodes as euler_nodes
    OUT.mkdir(parents=True,exist_ok=True)
    rows=modal_tests()
    physical=physical_tests()
    steps=[r for r in rows if r["history"]=="step"]
    pulses=[r for r in rows if r["history"]=="pulse"]
    metrics=dict(step_count=len(steps),pulse_count=len(pulses),
        max_step_relative=max(r["abs_error"]/abs(r["talbot"]) for r in steps),
        max_pulse_absolute=max(r["abs_error"] for r in pulses),
        max_physical_relative_L2=max(r["relative_wall_L2"] for r in physical),
        max_inversion_spread=max(r["reference_inversion_spread"] for r in rows),
        max_reference_radial_spread=max(r["reference_radial_spread"] for r in rows),
        max_spectral_refinement=max(r["spectral_refinement"] for r in rows))
    print(json.dumps(metrics,indent=2))
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
