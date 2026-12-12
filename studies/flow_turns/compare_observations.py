"""Compare spectral and FE solutions at common times and geographic locations."""
from paths import RESULTS_ROOT
import csv
import argparse
import numpy as np
from config import HERE, OUT, OBS, SNAPS, REGIONS, levels

REFERENCE = (RESULTS_ROOT/'directional_reference')
SLICES = {}
offset = 0
for name, (x, y) in REGIONS.items():
    SLICES[name] = slice(offset, offset+len(x))
    offset += len(x)

def read(path):
    with np.load(path) as f:
        a = dict(f)
    np.testing.assert_array_equal(a['t'], OBS)
    np.testing.assert_array_equal(a['snap'], SNAPS)
    for key in ('ret', 'flux', 'plume'):
        if not np.isfinite(a[key]).all():
            raise ArithmeticError(f'Nonfinite {key} in {path}')
    return a

def write(name, rows):
    with (OUT / (name+'.csv')).open('w', newline='') as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        table.writeheader()
        table.writerows(rows)

def measures(norm, m, f, mm, ff, mc, fc):
    signal=norm(f)
    err=norm(m-f)
    return dict(rmse=err, fe_rms=signal, relative_pct=100*err/signal if signal>=1e-6 else '',
                fe_refinement=norm(ff-f), spectral_refinement=norm(mm-m),
                fe_coarse_to_fine=norm(fc-ff), spectral_coarse_to_fine=norm(mc-mm),
                max_abs=np.max(abs(m-f)))

def run(controls=False):
    hist, maps, points, tests, contrasts = [], [], [], [], []
    for case in ('reverse','turn'):
        spec = {lev:read(OUT/f'{case}-{lev}.npz') for lev in levels}
        fe = {lev:read(REFERENCE/f'fe-{lev}-{case}.npz') for lev in levels}
        for level, v in spec.items():
            tests.append(dict(case=case,level=level,orders=' '.join(map(str,v['angular'])),
                max_projection=np.max(v['projection_errors']),max_overlap_edge=np.max(v['overlap_edge']),
                circuit_defect=float(v['energy']),interface_defect=float(v['interface']),
                fe_nodes=int(fe[level]['nodes'])))
        def compare(key):
            return [d[l][key] for l in ('extra','fine','coarse') for d in (spec,fe)]
        for key in ('ret','flux'):
            arrays=[x.reshape(len(OBS),-1) for x in compare(key)]
            for w,lo,hi in [('full',0,100),('startup',0,1./32),('pre-turn',0,5),('switch',5,6),('post-turn',5,100)]:
                keep=(OBS>=lo)&(OBS<=hi)
                def time_norm(v):
                    return np.sqrt(np.trapezoid(np.mean(v*v,axis=1),x=OBS[keep])/(hi-lo))
                hist.append(dict(case=case,observable=key,window=w,
                    **measures(time_norm,*[v[keep] for v in arrays])))
            for i,t in enumerate(OBS):
                points.append(dict(case=case,observable=key,t=t,
                    model=float(arrays[0][i,0]) if key=='ret' else np.sqrt(np.mean(arrays[0][i]**2)),
                    fe=float(arrays[1][i,0]) if key=='ret' else np.sqrt(np.mean(arrays[1][i]**2)),
                    **measures(lambda v:np.sqrt(np.mean(v*v)),*[v[i] for v in arrays])))
        arrays=compare('plume')
        for name,sl in SLICES.items():
            for i,t in enumerate(SNAPS):
                maps.append(dict(case=case,region=name,t=t,
                    **measures(lambda v:np.sqrt(np.mean(v*v)),*[v[i,sl] for v in arrays])))
        if controls:
            ctl='east' if case=='reverse' else 'east-half'
            model_control=read(OUT/f'{ctl}-extra.npz')
            ctl_path=REFERENCE/'fe-extra-east.npz' if case=='reverse' else RESULTS_ROOT/'speed_order/fe-extra-low-first.npz'
            fe_control=read(ctl_path)
            dr=spec['extra']['ret']-model_control['ret']
            ref=fe['extra']['ret']-fe_control['ret']
            for t,x,y in zip(OBS,dr,ref):
                contrasts.append(dict(case=case,t=t,signed_return_difference=x,fe_difference=y,error=x-y))
    for name,rows in [('histories',hist),('plumes',maps),('observations',points),('checks',tests)]:
        write(name,rows)
    if controls:
        write('direction-contrasts',contrasts)
        a,b=[read(OUT/f'{c}-extra.npz') for c in ('east','east-uninterrupted')]
        errors=[]
        for key in ('ret','flux','plume'):
            t=SNAPS if key=='plume' else OBS
            delta=a[key][t>5]-b[key][t>5]
            errors.append(dict(observable=key,peak_abs=np.max(abs(delta)),rms=np.sqrt(np.mean(delta**2))))
        write('identity-transfer',errors)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--controls',action='store_true')
    run(p.parse_args().controls)
