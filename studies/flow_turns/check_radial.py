"""Check the numerical radial continuation against the exact zero-flow Hankel ratio."""
import numpy as np
from scipy.special import hankel1e
from config import OUT
from spectral import jost_library
from compare_observations import write
r=np.array([1.,1.125,2.,6.,22.,50.,136.])
profile=jost_library()
rows=[]
for m in (0,1,5,13):
    for h in (.04+.061j,.6+.15j,2+1.72j,15+2.3j):
        y=np.empty(len(r),complex)
        assert profile(0.,float(m*m),h.real,h.imag,len(r),r.ctypes.data,y.ctypes.data)==0
        exact=hankel1e(m,h*r)/hankel1e(m,h)*np.exp(1j*h*(r-1))
        err=np.max(abs(y-exact)/abs(exact))
        rows.append(dict(order=m,h_real=h.real,h_imag=h.imag,max_relative=err))
        assert err<2e-10
write('radial-control',rows)
print('Worst relative radial error',max(row['max_relative'] for row in rows))
