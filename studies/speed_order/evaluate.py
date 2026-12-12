"""Time-weighted FE errors, within-method contrasts and the wall flux at a speed change."""
import csv
import numpy as np
from settings import OUT,OBS,SNAPS,ANGLES,LAGS,NEAR


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def read(name):
    with np.load(OUT/(name+'.npz')) as f: return dict(f)


def rms(a):
    return np.sqrt(np.mean(a*a,axis=-1))


def load():
    out={}
    for kind in ('model','fe'):
        for order in ('low-first','high-first'):
            for level in ('coarse','fine','extra'):
                row=read(f'{kind}-{level}-{order}')
                np.testing.assert_array_equal(row['t'],OBS)
                np.testing.assert_array_equal(row['snap'],SNAPS)
                for key in ('ret','flux','plume'): assert np.isfinite(row[key]).all()
                out[kind,order,level]=row
    return out


def line_contrast(time, nodes):
    """Uniform-stream line-source difference for two speed orders after t=5."""
    x, y = (a.reshape(-1, 1) for a in NEAR)
    u, w = np.polynomial.legendre.leggauss(nodes)
    field = np.zeros(x.size)
    # Emissions outside [1,5] have the same displacement in both histories.
    # Each integration interval has length 2, so the quadrature Jacobian is 1.
    for start in (1., 3.):
        emitted = start + 1 + u
        lag = time - emitted
        for first, second, sign in ((.25, 1., 1), (1., .25, -1)):
            drift = ((3-emitted)*first + 2*second if start==1 else (5-emitted)*second)
            drift += .5*(time-5)
            kernel = np.exp(-((x-drift)**2 + y*y)/(4*lag))/(4*np.pi*lag)
            field += sign*(kernel @ w)
    return field


def speed_checks(data):
    lo, hi = (data["fe", order, "extra"]["plume"] for order in ("low-first", "high-first"))
    comparisons = []
    for nodes in (32, 64):
        for time in (6, 20):
            i = np.flatnonzero(SNAPS==time).item()
            fe = (lo[i]-hi[i])[:NEAR[0].size]
            line = line_contrast(time, nodes)
            comparisons.append(dict(nodes=nodes, time=time, line_rms=rms(line), fe_rms=rms(fe),
                                    correlation=np.corrcoef(line, fe)[0,1], difference_rms=rms(line-fe)))
    write("line-source", comparisons)

    def norm(value):
        squared = np.mean(value.reshape(OBS.size, -1)**2, axis=1)
        return np.sqrt(np.trapezoid(squared, x=OBS))

    changes = []
    for order in ("low-first", "high-first"):
        fine, extra = (data["model", order, lev] for lev in ("fine", "extra"))
        for key in ("ret", "flux"):
            change = 100*norm(fine[key]-extra[key])/norm(extra[key])
            changes.append(dict(order=order, observable=key, observations=OBS.size, relative_pct=change))
    write("refinement", changes)


def pairs(data):
    direct=[]; contrasts=[]; histories=[]; resolution=[]
    speed_checks(data)
    obs=[('return','ret',OBS,slice(None)),('wall','flux',OBS,slice(None)),
         ('near','plume',SNAPS,slice(0,NEAR[0].size)),('far','plume',SNAPS,slice(NEAR[0].size,None))]
    for name,key,t,sl in obs:
        array={k:v[key].reshape(len(t),-1)[:,sl] for k,v in data.items()}
        d={(kind,level):array[kind,'low-first',level]-array[kind,'high-first',level]
           for kind in ('model','fe') for level in ('coarse','fine','extra')}
        for diff in d.values(): np.testing.assert_allclose(diff[t<=1],0.,atol=1e-13)
        m,f=d['model','extra'],d['fe','extra']; dr=rms(m-f)
        mr=rms(m-d['model','fine']); fr=rms(f-d['fe','fine'])
        tolerance=np.maximum.reduce((dr,mr,fr,np.full_like(t,1e-8)))
        amp,ampfe=rms(m),rms(f)
        ok=np.minimum(amp,ampfe)>tolerance
        if name=='return': ok &= (m[:,0]*f[:,0]>0)
        fe_signal=np.sqrt((rms(array['fe','low-first','extra'])**2+rms(array['fe','high-first','extra'])**2)/2)
        for i,ti in enumerate(t):
            contrasts.append(dict(observable=name,t=ti,model=m[i,0] if name=='return' else amp[i],
                                  fe=f[i,0] if name=='return' else ampfe[i],disagreement=dr[i],
                                  fe_refinement=fr[i],model_refinement=mr[i],threshold=tolerance[i],
                                  resolved=bool(ok[i]),FE_signal=fe_signal[i],
                                  contrast_pct=100*ampfe[i]/fe_signal[i] if fe_signal[i]>=1e-6 else ''))
        # Record any gaps or re-entry without interpolating between samples.
        times=t[t>=5]; flags=ok[t>=5]; changes=np.flatnonzero(np.diff(flags))+1
        for idx in np.split(np.arange(len(times)),changes):
            resolution.append(dict(observable=name,first=times[idx[0]],last=times[idx[-1]],
                                   observed_nodes=len(idx),resolved=bool(flags[idx[0]])))
        for order in ('low-first','high-first'):
            mm=array['model',order,'extra']; ff=array['fe',order,'extra']
            err=rms(mm-ff); denom=rms(ff)
            for i,ti in enumerate(t):
                direct.append(dict(observable=name,order=order,t=ti,rmse=err[i],
                    max_abs=np.max(abs(mm[i]-ff[i])),FE_rms=denom[i],
                    relative_pct=100*err[i]/denom[i] if denom[i]>=1e-6 else '',
                    fe_refinement=rms(ff[i]-array['fe',order,'fine'][i]),
                    model_refinement=rms(mm[i]-array['model',order,'fine'][i])))
            if name in ('return','wall'):
                for label,start,end in [('full',0,100),('switched',1,5),('common',5,100)]:
                    mask=(t>=start)&(t<=end)
                    def trms(v): return np.sqrt(np.trapezoid(v[mask]**2,x=t[mask])/(end-start))
                    histories.append(dict(observable=name,order=order,phase=label,
                        rmse=trms(err),relative_pct=100*trms(err)/trms(denom),
                        max_abs=np.max(abs(mm[mask]-ff[mask]))))
    write('contrasts',contrasts); write('direct',direct); write('histories',histories)
    write('resolution',resolution)


def paired(data):
    """Tabulate the contrast using each method's own two histories."""
    rows = []
    near = NEAR[0].size
    for t in (5, 6, 20, 100):
        for name, key, window in (("return", "ret", slice(None)), ("wall", "flux", slice(None)),
                                  ("near", "plume", slice(near)), ("far", "plume", slice(near, None))):
            row = dict(t=t, observable=name)
            clock = SNAPS if key == "plume" else OBS
            for kind in ("fe", "model"):
                x, y = (data[kind, order, "extra"][key][clock == t].ravel()[window]
                        for order in ("low-first", "high-first"))
                signal = np.sqrt(np.mean((x*x + y*y)/2))
                if kind == "fe":
                    visible = signal >= 1e-6
                row[kind+"_pct"] = 100*rms(x-y)/signal if visible else ""
            rows.append(row)
    write("paired", rows)


def compare(x, ref):
    return 100*np.linalg.norm(x-ref)/np.linalg.norm(ref)


def split(data):
    """Hold the wall trace fixed when isolating the initial ground field."""
    calc = data["model","low-first","extra"]
    fine = data["model","low-first","fine"]
    ref = data["fe","low-first","extra"]
    init = read("transfer-fe-extra")
    init_fine = read("transfer-fe-fine")
    rows = []
    for item in (init, init_fine):
        np.testing.assert_array_equal(LAGS, item["t"])
    for kind in ("low-first", "high-first"):
        for level in ("coarse", "fine", "extra"):
            record = data["model",kind,level]
            np.testing.assert_array_equal(LAGS, record["lags"])
            np.testing.assert_allclose(record["inherited"]+record["driven"], record["total"],
                                       rtol=0, atol=2e-11)
            np.testing.assert_array_equal(record["total"], record["flux"][np.isin(OBS, 5+LAGS)])
    for j, lag in enumerate(calc["lags"]):
        k = np.flatnonzero(ref["t"]==5+lag).item()
        full = ref["flux"][k]
        q = calc["total"][j]
        qi, qb = calc["inherited"][j], calc["driven"][j]
        rows.append(dict(lag=lag, inherited_rms=np.sqrt(np.mean(qi**2)),
            inherited_error_pct=compare(qi,init["flux"][j]),
            inherited_fe_change_pct=compare(init_fine["flux"][j],init["flux"][j]),
            inherited_spectral_change_pct=compare(fine["inherited"][j],qi),
            total_error_pct=compare(q,full), wall_only_error_pct=compare(qb,full),
            max_sum_error=np.max(abs(q-qi-qb))))
    write("split", rows)


if __name__ == "__main__":
    data = load()
    pairs(data)
    paired(data)
    split(data)
