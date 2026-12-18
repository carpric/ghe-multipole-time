"""Generate PGFPlots inputs from the two independent solutions in fixed coordinates."""
from paths import RESULTS_ROOT
from studies.plots import KELVIN_PER_UNIT
import csv
from pathlib import Path
import contourpy
from matplotlib import colormaps
import numpy as np
from PIL import Image

study=Path(__file__).resolve().parent
dest=RESULTS_ROOT/'plot_data'
turns=RESULTS_ROOT/'flow_turns'

def save(name,headers,*columns):
    np.savetxt(dest/(name+'.dat'),np.column_stack(columns),fmt='%.10g',header=headers,comments='')

def load(folder,name):
    with np.load(folder/name) as f: return dict(f)

def turned(method,case):
    return load(turns, f'{case}-extra.npz') if method=='model' else load(turns.parent/'directional_reference',f'fe-extra-{case}.npz')

with (turns/'direction-contrasts.csv').open() as stream:
    contrasts=list(csv.DictReader(stream))
for method in ('model','fe'):
    r,ob=[turned(method,c) for c in ('reverse','turn')]
    t=r['t']
    diffs=[]
    for c in ('reverse','turn'):
        rows=[row for row in contrasts if row['case']==c]
        np.testing.assert_array_equal([float(row['t']) for row in rows],t)
        key = 'signed_return_difference' if method == 'model' else 'fe_difference'
        diffs.append(KELVIN_PER_UNIT * np.array([float(row[key]) for row in rows]))
    idx=(t>0) if method=='model' else np.isin(t,[1/1024,1/256,1/64,1/16,.25,.5,1,2,3,5,5.25,5.5,6,7,7.625,8.75,10,12,15,20,30,50,75,100])
    save('turn-return-'+method,'t rev ob dRev dOb',t[idx],r['ret'][idx],ob['ret'][idx],*[d[idx] for d in diffs])
    # Match the speed history and observation time for each pair of bearings.
    east = turned(method, 'east')
    slow = turned(method, 'east-half') if method == 'model' else load(RESULTS_ROOT/'speed_order', 'fe-extra-low-first.npz')
    profiles = [case['flux'][np.flatnonzero(case['t'] == 100).item()]
                for case in (east, r, ob, slow)]
    ds=6 if method=='fe' else 1
    save('turn-wall-'+method,'angle east1 reverse ob east',np.linspace(0,360,97)[::ds],
         *[np.r_[v,v[0]][::ds] for v in profiles])
    # The near and far strips use coordinates along each final velocity.
    # Drop the duplicate centerline point at radius 24.
    local=sum((np.hypot(*np.meshgrid(np.arange(-12.,12.01,.5),np.arange(-12.,12.01,.5)))>=1.05).ravel())
    xc=np.r_[np.arange(3.,24.,.5),np.arange(24.,136.1,2.)]
    select=np.arange(len(xc)) if method=='model' else np.unique(np.r_[np.arange(0,len(xc),5),len(xc)-1])
    for case,archive,begin in [('reverse',r,local),('turn',ob,local+25*43+21*57)]:
        center=[]
        for when in [20.,100.]:
            field=archive['plume'][list(archive['snap']).index(when)]
            near=field[begin:begin+25*43].reshape(25,43)[12]
            far=field[begin+25*43:begin+25*43+21*57].reshape(21,57)[10]
            center.append(np.r_[near[:-1],far])
        save(f'centerline-{case}-{method}','distance t20 t100',xc[select],*[y[select] for y in center])
# Each raster is a bilinearly interpolated model field. The separate FE contour
# coordinates are extracted directly at the requested temperatures on the probe grid.
xy=np.arange(-12.,12.01,.5)
xx,yy=np.meshgrid(xy,xy)
keep=np.hypot(xx,yy)>=1.05
cmap=colormaps['viridis']
top=.30
for case,t,name in [('reverse',5,'hot'),('reverse',7,'early'),('reverse',100,'late'),('turn',100,'oblique')]:
    fields=[]
    for method in ('model','fe'):
        d=turned(method,case)
        full=np.full(keep.shape,np.nan)
        full[keep]=d['plume'][list(d['snap']).index(t),:keep.sum()]
        fields.append(full)
    arr,fe=fields
    # Fill only for interpolation next to the solid mask; hide the entire
    # unsampled central disk in the plot and leave the FE contours masked.
    from scipy.ndimage import distance_transform_edt
    nearest=distance_transform_edt(~keep,return_distances=False,return_indices=True)
    filled=arr[tuple(nearest)]
    raster=np.asarray(Image.fromarray(filled.astype('float32')).resize((392,392), Image.Resampling.BILINEAR))
    Image.fromarray(cmap(np.clip(raster/top,0,1),bytes=True)[::-1,:,:3]).save(dest/f'turn-{name}.png')
    ctr=contourpy.contour_generator(x=xy,y=xy,z=fe)
    lines=[np.vstack((line,[np.nan,np.nan])) for v in [.01,.04,.10,.20] for line in ctr.lines(v)]
    save(f'turn-contour-{name}','x y',*np.concatenate(lines).T)
Image.fromarray(cmap(np.linspace(0,1,512),bytes=True)[None,:,:3]).save(dest/'turn-gradient.png')
