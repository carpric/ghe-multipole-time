"""Standalone verification figure from saved observations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from assess import read
from schedule import CHECKS, LOAD, OBS, REGIONS, RESULTS, active

plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
model,fe = [read(kind,'extra') for kind in ('spectral','fe')]
fig,axes = plt.subplots(2,2,figsize=(9,6.1),layout='constrained')
a,b,c,d = axes.ravel()
colors = ('#236383','#ad5927','#18725b','#604a87')
starts = list(LOAD)+[100.]
a.step(starts,list(LOAD.values())+[.5],where='post',color=colors[0],lw=2)
a.set(ylabel=r'Imposed load $\hat q$',ylim=(-1.05,1.22),yticks=[-.75,0,.5,1])
a.annotate('Groundwater reverses',xy=(5,0),xytext=(8,.91),
           arrowprops=dict(arrowstyle='->',color='0.35'),fontsize=8)
markers=np.array([0,.125,.5,1,2,3,3.75,4.03125,4.5,5,6,7.5,8.03125,8.5,9,10,12,15,19,20.03125,21,24,30,40,60,75,100])
for i,attr in enumerate(('Supply','Return')):
    xs,ys=[],[]
    for left,right in zip(starts[:-1],starts[1:]):
        keep=(OBS>=left)&(OBS<=right)
        xs.extend(OBS[keep]); ys.extend(model['fluid_base'][keep]+LOAD[left]*model['offsets'][i])
    b.plot(xs,ys,color=colors[i],label=attr,lw=1.65)
    idx=np.searchsorted(OBS,markers)
    np.testing.assert_array_equal(OBS[idx],markers)
    b.plot(markers,fe['fluid_base'][idx]+np.array([active(LOAD,t) for t in markers])*fe['offsets'][i],
           'o',mfc='white',color=colors[i],ms=3,mew=.7)
b.set(ylabel='Normalized fluid temperature')
b.legend(frameon=False,fontsize=8)
for ax in (a,b):
    ax.set_xscale('symlog',linthresh=4,linscale=.8)
    ax.set_xlim(0,102);ax.set_xticks([0,2,4,8,20,50,100],['0','2','4','8','20','50','100'])
    ax.axvline(5,color='0.4',ls=':',lw=.8,zorder=0)
    ax.set_xlabel(r'Dimensionless time $\tau$')
angle=np.linspace(0,360,97)
offset=len(REGIONS['local'][0])
nnear=len(REGIONS['reverse-near'][0])
for t,col in zip((4.,8.,20.,100.),colors):
    i=np.flatnonzero(OBS==t).item()
    for source,fmt in ((model,'-'),(fe,'o')):
        v=np.r_[source['flux'][i],source['flux'][i,0]]
        every=slice(None,None,8) if fmt=='o' else slice(None)
        c.plot(angle[every],v[every],fmt,color=col,lw=1.5,ms=3.2,mfc='white',mew=.7)
    j=np.flatnonzero(CHECKS==t).item()
    for source,fmt in ((model,'-'),(fe,'o')):
        near=source['plume'][j,offset:offset+nnear].reshape(25,43)[12]
        far=source['plume'][j,offset+nnear:].reshape(21,57)[10]
        dist=np.r_[np.arange(3.,24.1,.5),np.arange(26.,136.1,2)]
        v=np.r_[near,far[1:]]
        every=slice(None,None,6) if fmt=='o' else slice(None)
        d.plot(dist[every],v[every],fmt,color=col,lw=1.5,ms=3.2,mfc='white',mew=.7)
c.set(xlabel='Geographic angle (degrees)',ylabel='Normalized wall flux',xticks=[0,90,180,270,360])
d.set(xlabel='Westward distance (borehole radii)',ylabel='Normalized ground temperature',xlim=(2.8,140),xscale='log')
d.set_xticks([3,6,12,24,48,96,136],['3','6','12','24','48','96','136'])
c.legend(handles=[Line2D([],[],color=col,label=rf'$\tau={t}$') for col,t in zip(colors,(4,8,20,100))],
         loc='best',frameon=False,ncol=2,fontsize=8)
for ax,title in zip((a,b,c,d),('(a) Injection, recovery, and extraction','(b) Circulating-fluid response',
                               '(c) Heat flux around the borehole','(d) Ground temperature on the west axis')):
    ax.set_title(title,loc='left',fontsize=10)
    ax.axhline(0,color='0.55',lw=.6,zorder=0);ax.grid(alpha=.15)
d.legend(handles=[Line2D([],[],color='0.2',label='Spectral'),Line2D([],[],ls='none',marker='o',mfc='white',
             color='0.2',ms=4,label='Finite elements')],loc='best',fontsize=8,frameon=False)
fig.savefig(RESULTS/'variable-load-verification.pdf')
