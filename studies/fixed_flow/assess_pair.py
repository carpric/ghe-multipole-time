"""Check return, angular flux and ground probes for the fixed-speed pair."""
import csv

import numpy as np

from paths import RESULTS_ROOT


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def write(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def relative(a, b, t):
    def norm(z):
        return np.sqrt(np.trapezoid(np.mean(z.reshape(t.size,-1)**2,axis=1),x=t))
    return 100*norm(a-b)/norm(b)


def fixed(directory, plots):
    def save(name, columns, *rows):
        np.savetxt(plots/f"{name}.dat", np.column_stack(rows), fmt="%.10g",
                   header=columns, comments="")

    records = []
    for kind in ("model", "fe"):
        c, s = [read(directory/f"{kind}-extra-{case}.npz") for case in ("conduction","steady")]
        t, snap = c["t"], c["snap"]
        idx = t>=1/16 if kind=="model" else np.isin(t,[1/16,.125,.25,.5,1,2,3,5,7,10,15,20,30,50,75,100])
        save(f"fixed-return-{kind}", "t conduction adv", t[idx], c["ret"][idx], s["ret"][idx])
        obs = np.ones(len(snap),bool) if kind=="model" else np.isin(snap,[1,2,3,5,7,10,15,20,30,50,75,100])
        save(f"fixed-probes-{kind}", "t cw ce sw se", snap[obs], *c["plume"][obs].T, *s["plume"][obs].T)
    for case in ("conduction", "steady"):
        calc, coarse, fe, fe_coarse = [read(directory/f"{m}-{level}-{case}.npz")
            for m in ("model","fe") for level in ("extra","fine")]
        for record in (calc, coarse, fe, fe_coarse):
            np.testing.assert_array_equal(record["t"], t)
            np.testing.assert_array_equal(record["snap"], snap)
        for key in ("ret","flux"):
            records.append(dict(case=case, observable=key, time="0-100", spectral="", fe="",
                error_pct=relative(calc[key],fe[key],t), spectral_refinement_pct=relative(coarse[key],calc[key],t),
                fe_refinement_pct=relative(fe_coarse[key],fe[key],t)))
        for time in (1,10,100):
            for label, key, j in (("return","ret",None),("west","plume",0),("east","plume",1)):
                def sample(x):
                    return x[key][t==time].item() if j is None else x[key][snap==time,j].item()
                records.append(dict(case=case, observable=label, time=time, spectral=sample(calc),
                    fe=sample(fe), error_pct="", spectral_refinement_pct="", fe_refinement_pct=""))
    write(directory/"checks.csv",records)


if __name__ == "__main__":
    fixed(RESULTS_ROOT/"conduction", RESULTS_ROOT/"plot_data")
