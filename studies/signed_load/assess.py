"""One-sided history norms, spatial errors, and controls for the signed schedule."""
from paths import RESULTS_ROOT
import csv

import numpy as np

from schedule import CHECKS, CHI, HERE, LOAD, OBS, REGIONS, RESULTS, WINDOWS, active


def write(name, rows):
    with (RESULTS/name).open('w',newline='') as stream:
        table = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


def read(kind,level):
    with np.load(RESULTS/f'{kind}-{level}.npz') as archive:
        data = dict(archive)
    np.testing.assert_array_equal(data['time'],OBS)
    np.testing.assert_array_equal(data['snapshots'],CHECKS)
    return data


def sides(data, name, times, keep):
    if name == 'wall_flux':
        values = data['flux'][keep]
        return values[:-1], values[1:]
    load = np.array([active(LOAD,t) for t in times[:-1]])
    offset = data['offsets'][0 if name=='supply' else 1]
    values = data['fluid_base'][keep]
    # Each integration interval uses the same load at both ends. At a switch
    # the adjacent interval uses the other one-sided algebraic fluid value.
    return ((values[:-1] + load*offset)[:,None], (values[1:] + load*offset)[:,None])


def errors(arrays, norm):
    model,reference,model_prev,reference_prev = arrays
    rms = norm(reference)
    discrepancy = norm(model-reference)
    return dict(rmse=discrepancy,fe_rms=rms,relative_pct=100*discrepancy/rms if rms>=1e-6 else '',
                spectral_refinement_rms=norm(model-model_prev),
                fe_refinement_rms=norm(reference-reference_prev),max_abs=np.max(abs(model-reference)))


def assess():
    data = [read(kind,level) for level in ('extra','fine') for kind in ('spectral','fe')]
    hist = []
    for a,b in [(0,100),(0,4),(4,8),(8,20),(20,100)]:
        keep = (OBS>=a)&(OBS<=b)
        t = OBS[keep]
        for name in ('supply','return','wall_flux'):
            arrays = [np.stack(sides(d,name,t,keep)) for d in data]
            def norm(v):
                return np.sqrt(np.diff(t)@np.mean(v*v,axis=(0,2))/(b-a))
            hist.append(dict(start=a,end=b,observable=name,**errors(arrays,norm)))
    write('history-errors.csv',hist)
    fields = []
    offset = 0
    for name in WINDOWS:
        sl = slice(offset,offset+len(REGIONS[name][0]))
        offset = sl.stop
        for i,t in enumerate(CHECKS):
            arrays = [d['plume'][i,sl] for d in data]
            fields.append(dict(time=t,window=name,**errors(arrays,lambda v:np.sqrt(np.mean(v*v)))))
    write('plume-errors.csv',fields)
    example = []
    for t in (0.,4.,5.,8.,12.,20.,30.,100.):
        loads = [active(LOAD,t)]
        if t in LOAD and t>0:
            loads.insert(0,active(LOAD,np.nextafter(t,0)))
        i = np.flatnonzero(OBS==t).item()
        for side,q in zip(('before','after') if len(loads)==2 else ('at',),loads):
            row = dict(time=t,side=side,load=q)
            for kind,d in zip(('spectral','fe'),data[:2]):
                f = d['fluid_base'][i]+q*d['offsets']
                row.update({kind+'_supply':f[0],kind+'_return':f[1],
                            kind+'_mean_wall_flux':d['flux'][i].mean()})
            example.append(row)
    write('observations.csv',example)
    checks=[]
    for kind,level,d in zip(('spectral','fe')*2,('extra','extra','fine','fine'),data):
        path = RESULTS_ROOT/('flow_turns' if kind=='spectral' else 'directional_reference')
        name = f'reverse-{level}' if kind=='spectral' else f'fe-{level}-reverse'
        with np.load(path/f'{name}.npz') as unit_load:
            test=unit_load['t']<=4
            idx=np.searchsorted(OBS,unit_load['t'][test])
            np.testing.assert_array_equal(OBS[idx],unit_load['t'][test])
            return_delta=np.max(abs(unit_load['ret'][test]-d['fluid_base'][idx]-d['offsets'][1]))
            flux_delta=np.max(abs(unit_load['flux'][test]-d['flux'][idx]))
            assert return_delta<1e-9 and flux_delta<1e-8
        checks.append(dict(solver=kind,level=level,initial_return_prefix=return_delta,
                           initial_flux_prefix=flux_delta,max_balance_defect=float(d['energy']),
                           drop_coefficient_error=abs(np.diff(d['offsets'])[0]+CHI),
                           interface_defect=float(d['interface']) if kind=='spectral' else '',
                           projection_mismatch=d['projection'].max() if kind=='spectral' else '',
                           overlap_edge=d['edge'].max() if kind=='spectral' else '',
                           fe_nodes=int(d['nodes']) if kind=='fe' else ''))
    write('checks.csv',checks)


if __name__=='__main__':
    assess()
