"""Export matched speed histories, angular fluxes, and plume contrasts for PGFPlots."""
from paths import RESULTS_ROOT
from studies.plots import KELVIN_PER_UNIT
from pathlib import Path
import numpy as np
import contourpy
from PIL import Image
from matplotlib import colormaps

study = Path(__file__).resolve().parent
source = RESULTS_ROOT/'speed_order'
dest = RESULTS_ROOT/'plot_data'

def save(name, headers, *columns):
    np.savetxt(dest / (name + '.dat'), np.column_stack(columns), header=headers,
               comments='', fmt='%.10g')

def load(method, order):
    with np.load(source / f'{method}-extra-{order}-first.npz') as f:
        return dict(f)

contrast = {}
for method in ('model', 'fe'):
    a, b = [load(method, order) for order in ('low', 'high')]
    t = a['t']
    idx = np.flatnonzero((t>=1) & (t<=20))
    if method == 'fe':
        idx = np.unique(np.r_[idx[::9],idx[-1]])
    delta_k = (a['ret'] - b['ret']) * KELVIN_PER_UNIT
    save('speed-return-'+method, 't diff low high', t[idx], delta_k[idx], a['ret'][idx], b['ret'][idx])
    angle = np.linspace(0,360,97)
    fx = a['flux'] - b['flux']
    profiles = [np.r_[q,q[0]] * 100 for q in fx[np.isin(t,[5,6])]]
    every = 6 if method=='fe' else 1
    save('speed-wall-'+method,'angle at5 at6',angle[::every],*[v[::every] for v in profiles])
    contrast[method] = a['plume'] - b['plume']

windows = [('near',6,np.arange(3,24.1,.5),np.arange(-6,6.1,.5),slice(0,1075),1000,13),
           ('far',50,np.arange(24,136.1,2.),np.arange(-20,20.1,2.),slice(1075,None),10000,2.8)]
for name,time,x,y,indices,scale,top in windows:
    row = list(a['snap']).index(time)
    calc, ref = [scale*contrast[kind][row,indices].reshape(len(y),len(x)) for kind in ('model','fe')]
    samples = Image.fromarray(calc.astype('float32'))
    raster = np.asarray(samples.resize((len(x)*8,len(y)*8), Image.Resampling.BILINEAR))
    color = colormaps['YlGnBu'](np.clip(raster/top,0,1),bytes=True)
    Image.fromarray(color[::-1,:,:3]).save(dest/f'speed-{name}.png')
    level = np.maximum(calc.max(),ref.max()) * np.array([.15,.45,.75])
    c = contourpy.contour_generator(x=x,y=y,z=ref)
    paths = [np.vstack((line, [np.nan,np.nan])) for v in level for line in c.lines(v)]
    save('speed-contour-'+name,'x y',*np.concatenate(paths).T)
bar = colormaps['YlGnBu'](np.linspace(0,1,512),bytes=True)[None,:,:3]
Image.fromarray(bar).save(dest/'speed-gradient.png')
