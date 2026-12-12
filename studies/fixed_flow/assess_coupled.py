"""Compare fluid histories and temperature fields at fixed groundwater velocity."""
from paths import RESULTS_ROOT
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=(RESULTS_ROOT/HERE.name)
FE=RESULTS_ROOT/"fixed_reference"


def load(case,pe,level="fine",window="early",field=False):
    return np.load(OUT/f"{case}-pe{pe:g}-{level}-{window}{'-field' if field else ''}.npz")


def earlier(case,pe,fine=True):
    level = "fine" if fine else "coarse"
    with np.load(FE/f"{case}-pe{pe:g}-{level}-early.npz") as data:
        return data["time"], data["fluid"], data["wall"]



def at(t,v,ts):
    i=np.searchsorted(t,ts)
    np.testing.assert_allclose(t[i],ts,rtol=0,atol=5.e-12)
    return v[i]


def field_reference(pe,fine=True):
    level = "fine" if fine else "coarse"
    with np.load(FE/f"single-pe{pe:g}-{level}-early.npz") as data:
        return data["field"]



def amp(v): return float(np.max(np.abs(v)))
def rms(v): return float(np.sqrt(np.mean(v*v)))
def rel(a,b): return float(100*np.linalg.norm(a-b)/np.linalg.norm(b))


def metrics():
    summary={}
    for case,pe in [('single',.5),('single',4.),('parallel',2.)]:
        size,cols=(2,[0,1]) if case=="single" else (4,[0,2,3])
        t,fe,w=earlier(case,pe)
        u,fec,wc=earlier(case,pe,False)
        a,b=load(case,pe),load(case,pe,"coarse")
        ts=np.arange(1.,65.)/16.
        A,B=at(a['t'],a['F'][:,cols],ts),at(b['t'],b['F'][:,cols],ts)
        v=at(t,fe,ts); vc=at(u,fec,ts)
        item=dict(supply_rms=rms(A[:,0]-v[:,0]),legs_max=amp(A-v),legs_refinement=amp(A-B),
                  fe_legs_refinement=amp(v-vc),wall_rms=rms(at(a['t'],a['wall'],ts)-at(t,w,ts)))
        l=load(case,pe,window='long')
        c=load(case,pe,"coarse",'long')
        lf=np.load(FE/f"fe-{size}p-{pe:g}-fine.npz")
        lc=np.load(FE/f"fe-{size}p-{pe:g}-base.npz")
        ts=np.array([6.,10.,20.,50.,100.])
        f=at(lf['time'],lf['fluid'][:,cols,0],ts); fc=at(lc['time'],lc['fluid'][:,cols,0],ts)
        A,B=at(l['t'],l['F'][:,cols],ts),at(c['t'],c['F'][:,cols],ts)
        item.update(late_max=amp(A-f),late_refinement=amp(A-B),late_fe_refinement=amp(f-fc),
                    endpoint_direct=A[-1].tolist(),endpoint_fe=f[-1].tolist())
        if case=="single":
            a,b=load(case,pe,field=True),load(case,pe,'coarse',field=True)
            f=field_reference(pe); fc=field_reference(pe,False)
            for material in ('ground','grout'):
                idx=a[material] & np.isfinite(f) & np.isfinite(fc)
                X,Y,fr,fcr=(z[idx] for z in (a['T'],b['T'],f,fc))
                item[material]=dict(n=int(sum(idx.ravel())),rms=rms(X-fr),relative=rel(X,fr),fe_refinement=rel(fcr,fr),
                                    method_refinement=rel(Y,X),max=amp(X-fr))
            at_center=np.argmin(abs(a['axis']))
            for pos in (-2.,2.):
                j=np.argmin(abs(a['axis']-pos))
                item[f"ground_at_{pos:g}"]=float(a['T'][at_center,j])
            late_field=load(case,pe,window="long",field=True)
            axis=late_field["axis"]
            ix,iy=(np.flatnonzero(np.isclose(axis,v)).item() for v in (2.,0.))
            probe=np.flatnonzero(np.isclose(lf["x"],2.) & np.isclose(lf["y"],0.)).item()
            i100=np.flatnonzero(np.isclose(lf["time"],100.)).item()
            item["downstream_at_100"]=dict(multipoles=float(late_field["T"][iy,ix]),
                                           fe=float(lf["field"][i100,probe,0]))
        summary[f"{case}-{pe:g}"]=item
    a,b,c=(np.load(OUT/f'switch-fine-{key}.npz') for key in ('spectral','fe','constant'))
    ac,bc=(np.load(OUT/f'switch-coarse-{key}.npz') for key in ('spectral','fe'))
    # Sample all methods on the common positive half-rate endpoints.
    t=ac['t']; mask=t>1.; ts=t[mask]
    F,E,C=[at(n['t'],n['F'],ts) for n in (a,b,c)]
    i,j=np.unravel_index(np.argmax(abs(F-C)),F.shape)
    summary['switch']=dict(n=len(ts),maximum_after=amp(F-E),fe_refinement=amp(E-at(bc['t'],bc['F'],ts)),
      method_refinement=amp(F-at(ac['t'],ac['F'],ts)),splice_peak=amp(F-C),time_peak=float(ts[i]),pipe_peak=int(j+1),
      outlet2_at_first=[float(v[0,2]) for v in (F,E,C)],splice_error_at_4=amp(F[-1]-C[-1]),
      first_F=a['F'][127:130].tolist(), first_Q=a['Q'][127:130].tolist())
    fixed_fe=np.load(OUT/"switch-fine-fe-constant.npz")
    fe_history_effect=E-at(fixed_fe["t"],fixed_fe["F"],ts)
    summary["switch"].update(fe_history_effect_first_B=float(fe_history_effect[0,3]),
                             fe_history_effect_at_4=amp(fe_history_effect[-1]),
                             history_effect_max_difference=amp((F-C)-fe_history_effect))
    return summary

if __name__=="__main__":
    out=metrics()
    (OUT/"comparisons.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
