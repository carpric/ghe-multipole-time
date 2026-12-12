"""Separate angular-resolution check on the common conduction startup."""
from paths import RESULTS_ROOT
import numpy as np
from config import OUT,HERE,OBS
from compare_observations import read,REFERENCE,SLICES,write

fe=read(REFERENCE/'fe-extra-reverse.npz')
main=read(OUT/'reverse-extra.npz')
with np.load(RESULTS_ROOT/'single_u/fe-extra.npz') as archive:
    first=archive['plume'][archive['snap']==.25][0]
rows=[]
for n in (9,12,16):
    with np.load(OUT/f'startup-order-{n}.npz') as d:
        t=d['t'];keep=t<=1/32
        np.testing.assert_array_equal(t,OBS[OBS<=.25])
        for k in ('ret','flux'):
            m=d[k][keep].reshape(sum(keep),-1)
            v=fe[k][OBS<=1/32].reshape(m.shape)
            if n==9: np.testing.assert_allclose(d[k],main[k][OBS<=.25],atol=2e-12,rtol=0)
            def rms(x):return np.sqrt(np.trapezoid(np.mean(x*x,axis=1),x=t[keep])*32)
            rows.append(dict(order=n,observable=k,window='0 to 1/32',rmse=rms(m-v),fe_rms=rms(v),pct=100*rms(m-v)/rms(v)))
        m=d['plume_at_quarter'][SLICES['east-near']]
        v=first[:len(m)]
        rmse=np.sqrt(np.mean((m-v)**2));signal=np.sqrt(np.mean(v**2))
        rows.append(dict(order=n,observable='plume-east-near',window='1/4',rmse=rmse,fe_rms=signal,pct=100*rmse/signal if signal>=1e-6 else ''))
write('startup-resolution',rows)
