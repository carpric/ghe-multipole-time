"""Evaluate the physical-cut density from a Mathieu cross-product at r=1."""
from functools import lru_cache
import mpmath as mp
import numpy as np
from scipy.special import mathieu_a


def exponent_seed(a, q):
    """Taylor evaluation of the even angular fundamental solution over one period."""
    step = np.pi/24
    u, du = 1+0j, 0j
    for i in range(24):
        z = i*step
        v = [2*q*np.cos(2*z), -4*q*np.sin(2*z)*step]
        for j in range(2,28):
            v.append(-4*step**2*v[j-2]/(j*(j-1)))
        v[0] -= a
        c = [u,step*du]
        for j in range(26):
            c.append(step**2*sum(v[l]*c[j-l] for l in range(j+1))/((j+1)*(j+2)))
        u,du = sum(c),sum(j*c[j] for j in range(1,len(c)))/step
    return np.arccos(complex(u))/np.pi


def ratios(nu, a, q, terms, side):
    tail = mp.mpc(0)
    values = []
    for m in range(terms,0,-1):
        tail = -q/((nu+2*side*m)**2-a+q*tail)
        values.append(tail)
    return values[::-1]


@lru_cache(maxsize=24)
def modified_i(k, terms, digits):
    return [mp.besseli(j,k) for j in range(terms+2)]


def product(k, a, p, terms=25, digits=40):
    """S_0 and its log-radius derivative. Generic, nondegenerate offset-zero case."""
    with mp.workdps(digits):
        q = mp.mpc(p)*k
        def characteristic(nu):
            return nu**2-a+q*(ratios(nu,a,q,terms,1)[0]+ratios(nu,a,q,terms,-1)[0])
        seed = mp.mpc(exponent_seed(a,complex(q)))
        # At static characteristic values the monodromy has a double multiplier.
        # The even ce0 case used below has a symmetric eigenvector with nu=0.
        if p == k:
            if not np.isclose(a, mathieu_a(0,-k*k), rtol=2e-14, atol=1e-15):
                raise ValueError("The static product check implements ce0. Other parities may need a different offset.")
            nu = mp.mpf(0)
        else:
            nu = mp.findroot(characteristic,seed,tol=mp.mpf(10)**(-digits+9))
        coeff = {0:mp.mpc(1)}
        for side in [-1,1]:
            for m,step_ratio in enumerate(ratios(nu,a,q,terms,side),1):
                coeff[side*m] = coeff[side*(m-1)]*step_ratio
        kval = {0:mp.besselk(nu,p),1:mp.besselk(nu+1,p)}
        for j in range(1,terms+1):
            kval[j+1] = kval[j-1]+2*(nu+j)*kval[j]/p
        for j in range(0,-terms-1,-1):
            kval[j-1] = kval[j+1]-2*(nu+j)*kval[j]/p
        iv = modified_i(k,terms,digits)
        val = mp.fsum(coeff[j]*kval[j]*iv[abs(j)] for j in coeff)
        dr = mp.fsum(-coeff[j]*(p*(kval[j-1]+kval[j+1])*iv[abs(j)]
                      + k*kval[j]*(iv[abs(j-1)]+iv[abs(j+1)]))/2 for j in coeff)
        return val,dr


def rho(k,a,h,terms=25,digits=40):
    v,_ = product(k,a,-mp.j*h,terms,digits)
    return float(1/(2*abs(v)**2))
