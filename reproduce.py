"""Recalculate the physical studies or reanalyze their numerical records."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
REF=ROOT/"reference"
REVERSALS={
    "gradual-reversal": ("gradual_reversal", "gradual", ("errors", "orders", "resolution")),
    "parallel-reversal": ("parallel_reversal", "parallel", ("errors", "branches")),
    "line-source": ("return_comparison", "line-comparison",
                    ("line-5", "line-20", "line-50", "line-difference", "east-controls")),
}
TOPICS=("radial-measure","fixed-flow","conduction","speed-order","groundwater-turns","signed-load",
        "late-reversals", *REVERSALS)


def run(out, script, *args):
    env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/"verification")]),
             GHE_RESULTS_DIR=str(out), MPLBACKEND="Agg")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        env[key]="1"
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,env=env,check=True)


def verify_csv(fresh, expected, rtol=1e-6, atol=1e-9):
    with fresh.open() as f,expected.open() as g:
        a,b=csv.DictReader(f),csv.DictReader(g)
        if a.fieldnames!=b.fieldnames: raise ValueError(f"Columns differ: {fresh}")
        for x,y in zip(a,b,strict=True):
            for key, value in y.items():
                try: numeric=float(value)
                except ValueError:
                    if x[key]!=value: raise ValueError(f"Label differs in {fresh}: {key}")
                else:
                    if not np.isclose(float(x[key]),numeric,rtol=rtol,atol=atol,equal_nan=True):
                        raise ValueError(f"Discrepancy in {fresh.name}, {key}: {x[key]} versus {value}")


def bearings(out):
    run(out, "studies/flow_turns/decompose.py")
    for name in ("summary.csv", "checks.csv"):
        verify_csv(out/"bearings"/name, REF/"bearings"/name)
    for case in ("reverse", "turn", "equal"):
        for method in ("spectral", "fe"):
            path = Path("bearings")/f"{case}-{method}.npz"
            with np.load(out/path) as a, np.load(REF/path) as b:
                for key in ("t", "turn", "fixed", "east"):
                    np.testing.assert_allclose(a[key], b[key], rtol=1e-7, atol=1e-10,
                                               err_msg=f"{case} {method} {key}")


def conduction(out):
    run(out, "studies/fixed_flow/assess_pair.py")
    verify_csv(out/"conduction/checks.csv", REF/"conduction/checks.csv")


def late_reversals(out):
    """Evaluate independently completed histories, then check the reported quantities."""
    run(out, "studies/late_reversals/figure.py")
    collect_data(out,"late_reversals")
    for name in ("histories", "maps", "spacetime", "controls", "events", "transfer",
                 "observations", "geographic-checks", "matched-lags", "truncation", "contrast"):
        path = Path("late_reversals") / f"{name}.csv"
        verify_csv(out/path, REF/path)


def collect_data(out, name):
    for path in (out/name/"data").iterdir():
        shutil.copyfile(path, out/"plot_data"/path.name)


def reversal_metrics(topic, out, *, solve_late=False):
    folder, _, tables = REVERSALS[topic]
    if topic=="line-source":
        run(out, "studies/late_reversals/compare_returns.py",
            *(["--solve-late"] if solve_late else []))
    else:
        run(out, f"studies/{folder}/assess.py")
    for name in tables:
        path = Path(folder)/(name+".csv")
        verify_csv(out/path, REF/path)
    collect_data(out, folder)


def replay(topic, out):
    # Only the trajectories needed to form the requested comparison are copied.
    if topic=="late-reversals":
        paths = list((REF/"late_reversals").glob("*.npz"))
    else:
        paths = list((REF/REVERSALS[topic][0]).glob("*.npz"))
    if topic in ("line-source","gradual-reversal"):
        east="east" if topic=="line-source" else "east-uninterrupted"
        paths.extend(REF/"flow_turns"/f"{c}-extra.npz" for c in ("reverse",east))
        paths.extend(REF/"directional_reference"/f"fe-extra-{c}.npz" for c in ("reverse","east"))
    if topic=="line-source":
        paths.extend(REF/"late_reversals"/f"{name}-{turn}.npz"
                     for turn in (20,50) for name in ("fe-extra","model-extra","control"))
    for path in paths:
        shutil.copyfile(path, out/path.relative_to(REF))
    if topic=="late-reversals":
        late_reversals(out)
    else:
        reversal_metrics(topic,out)


def speed_order(out):
    run(out, "studies/speed_order/evaluate.py")
    run(out, "studies/fixed_flow/speed_fields.py")
    for name in ("histories", "contrasts", "direct", "resolution", "paired", "split",
                 "line-source", "refinement"):
        table = Path("speed_order")/(name+".csv")
        verify_csv(out/table, REF/table)


def check_histories(out):
    """Check transfer and conservation directly from the calculated trajectories."""
    rows = []
    for study, cases, levels in (
            ("conduction", ("conduction", "steady"), ("extra", "fine")),
            ("speed_order", ("high-first", "low-first"), ("coarse", "extra", "fine"))):
        for level in levels:
            for case in cases:
                name = f"model-{level}-{case}"
                path = Path(study)/(name+".npz")
                with np.load(out/path) as data, np.load(REF/path) as expected:
                    for key in ("t", "snap", "angular", "lags"):
                        np.testing.assert_array_equal(data[key], expected[key])
                    for key in ("ret", "flux", "plume", "inherited", "driven", "total"):
                        np.testing.assert_allclose(data[key], expected[key], rtol=1e-7, atol=1e-10,
                                                   err_msg=f"{name} {key}")
                    rows.append(dict(study=study, case=name, observations=len(data["t"]),
                                     angular_orders=" ".join(map(str, data["angular"])),
                                     projection=max(data["projection_errors"]),
                                     edge=max(data["overlap_edge"], default=0),
                                     heat_balance=data["energy"].item(),
                                     interface=data["interface"].item()))
    with (out/"diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    verify_csv(out/"diagnostics.csv", REF/"diagnostics.csv")
    # Same speed schedule as the eastward control, sampled on different plume grids.
    with (np.load(out/"speed_order/model-extra-low-first.npz") as low,
          np.load(out/"flow_turns/east-half-extra.npz") as east):
        for key in ("t", "ret", "flux"):
            np.testing.assert_allclose(low[key], east[key], rtol=0, atol=2e-12)


def metrics(out, *, evaluated=False):
    if not evaluated:
        conduction(out)
        speed_order(out)
        late_reversals(out)
        for topic in REVERSALS:
            reversal_metrics(topic,out)
    check_histories(out)
    for script,args in [
        ("fixed_flow/assess_coupled",[]),
        ("flow_turns/compare_observations",["--controls"]),("flow_turns/early_check",[]),
        ("signed_load/assess",[]),("fixed_flow/fixed_fields",[]),
        ("fixed_flow/directional_fields",[]),
        ("fixed_flow/signed_response",[]),("signed_load/figure",[])]:
        run(out,"studies/"+script+".py",*args)
    bearings(out)
    for study,files in {"flow_turns":["histories","plumes","direction-contrasts","identity-transfer"],
                        "signed_load":["history-errors","observations","plume-errors"]}.items():
        for f in files:
            verify_csv(out/study/(f+".csv"),REF/study/(f+".csv"))
    got=json.loads((out/"fixed_flow/comparisons.json").read_text())
    expected=json.loads((REF/"fixed_flow/comparisons.json").read_text())
    def compare(x,y):
        if isinstance(y,dict):
            if x.keys()!=y.keys(): raise ValueError("Different circuit observables")
            for k in y: compare(x[k],y[k])
        else: np.testing.assert_allclose(x,y,rtol=2e-6,atol=1e-9)
    compare(got,expected)


def calculate(topic,out,*,reuse=False,workers=2):
    def study(script,*args):
        run(out,"studies/"+script+".py",*args)
    if topic=="radial-measure":
        study("radial_measure/assess")
        study("radial_measure/check_products")
        study("flow_turns/check_radial")
    elif topic=="fixed-flow":
        run(out,"verification/fixed/early_reference.py")
        for case,n,pe in (("single",2,.5),("single",2,4),("parallel",4,2)):
            for lev in ("base","fine"):
                run(out,"verification/fixed/long_reference.py",n,pe,lev)
            for lev in ("coarse","fine"):
                for window in ("early","long"):
                    spatial=["--field"] if n==2 and (window=="early" or lev=="fine") else []
                    study("fixed_flow/coupled","--case",case,"--pe",pe,"--level",lev,"--window",window,*spatial)
        for method in ("fe","fe-constant","direct"):
            study("fixed_flow/switch",method)
        study("fixed_flow/assess_coupled")
    elif topic=="conduction":
        for lev in ("fine", "extra"):
            for case in ("conduction", "steady"):
                study("flow_turns/run", case, lev)
            study("fixed_flow/steady_pair", lev)
        conduction(out)
    elif topic=="speed-order":
        for lev in ("coarse", "fine", "extra"):
            for case in ("low-first", "high-first"):
                study("flow_turns/run", case, lev)
            study("speed_order/trajectories", lev)
        speed_order(out)
    elif topic=="groundwater-turns":
        for lev in ("coarse","fine","extra"):
            study("directional_reference/solve",lev)
            for name in ("reverse","turn"):
                study("flow_turns/run",name,lev)
        for name in ("east","east-half","east-uninterrupted"):
            study("flow_turns/run",name,"extra")
        study("single_u/finite_elements","extra")
        for order in (9,12,16):
            study("flow_turns/run","reverse","extra","--startup-order",order)
        if not (out/"speed_order/fe-extra-low-first.npz").is_file():
            study("speed_order/trajectories","extra")
        study("flow_turns/compare_observations","--controls")
        study("flow_turns/early_check")
        calculate("bearing-controls", out, reuse=True)
    elif topic=="late-reversals":
        study("late_reversals/calculate", "--workers", workers)
        late_reversals(out)
    elif topic in REVERSALS:
        if not reuse and topic in ("gradual-reversal","line-source"):
            east="east" if topic=="line-source" else "east-uninterrupted"
            for case in ("reverse",east):
                study("flow_turns/run",case,"extra")
            study("directional_reference/solve","extra","--cases","reverse","east")
        if topic=="gradual-reversal":
            for level in ("fine","extra"):
                study("gradual_reversal/calculate",level)
                for n in (2,4,8,16):
                    study("gradual_reversal/calculate",level,n)
        elif topic=="parallel-reversal":
            study("parallel_reversal/branch_bound")
            for level in ("fine","extra"):
                for case in ("reverse","east"):
                    study("parallel_reversal/multipoles",level,case)
                    study("parallel_reversal/fe",level,case)
        reversal_metrics(topic,out,solve_late=not reuse)
    elif topic=="bearing-controls":
        for case in ("reverse", "turn", "equal"):
            for method in ("spectral", "fe"):
                study("flow_turns/controls", method, case, *(["--reuse"] if reuse else []))
        bearings(out)
    elif topic=="reversal-timing":
        folder=out/"timing"
        folder.mkdir(exist_ok=True)
        def timed(method):
            run(folder, "studies/flow_turns/controls.py", method, "timing")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(timed, ("spectral", "fe")))
        for name, path in [("spectral","flow_turns/reverse-extra.npz"),
                           ("fe","directional_reference/fe-extra-reverse.npz")]:
            with np.load(folder/path) as got, np.load(REF/path) as expected:
                for key in ("t", "ret", "flux", "plume"):
                    np.testing.assert_allclose(got[key], expected[key], rtol=1e-6, atol=1e-9)
    elif topic=="signed-load":
        for lev in ("fine","extra"):
            study("signed_load/solve_fe",lev)
            study("signed_load/solve_spectral",lev)
            if not (out/"flow_turns"/f"reverse-{lev}.npz").is_file():
                study("flow_turns/run","reverse",lev)
            if not (out/"directional_reference"/f"fe-{lev}-reverse.npz").is_file():
                study("directional_reference/solve",lev)
        study("signed_load/assess")
        study("signed_load/figure")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=["check","assess","all","bearing-controls","reversal-timing","laguerre-check",*TOPICS])
    parser.add_argument("--out", type=Path, help="Output directory for this command")
    parser.add_argument("--replay", action="store_true",
                        help="Reanalyze stored reversal or line-source trajectories")
    parser.add_argument("--plots", action="store_true",
                        help="Export editable PGFPlots sources and compile with TeX when available")
    parser.add_argument("--workers", type=int, default=2,
                        help="Processes for the inherited plume in late-reversals (default 2)")
    args=parser.parse_args()
    arg=args.study
    if args.replay and arg not in ("late-reversals",*REVERSALS):
        parser.error("Use --replay with a reversal study or line-source, or use assess for all records.")
    if args.plots and arg not in ("assess","all","late-reversals",*REVERSALS):
        parser.error("Use --plots with assess, all, a reversal study or line-source.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    default={"assess":"from-records", "laguerre-check":"verification/laguerre"}.get(arg,"recalculated")
    if args.replay:
        default="from-records"
    directory=args.out.resolve() if args.out else ROOT/"results"/default
    if directory==ROOT or directory==REF or REF in directory.parents:
        parser.error("Choose an output directory outside the saved reference records.")
    if arg=="laguerre-check":
        directory.mkdir(parents=True,exist_ok=True)
        run(directory, "verification/laguerre/check.py")
        name="independent-cross-check.csv"
        verify_csv(directory/name, ROOT/"verification/laguerre"/name, atol=1e-11)
        print("Optional comparison:", directory/name)
        sys.exit(0)
    for name in [*(p.name for p in REF.iterdir() if p.is_dir()),"plot_data"]:
        (directory/name).mkdir(parents=True,exist_ok=True)
    if arg=="check":
        run(directory,"studies/check_case.py")
        run(directory,"studies/gradual_reversal/inputs.py")
        run(directory,"studies/parallel_reversal/branch_bound.py")
        run(directory,"studies/late_reversals/compare_returns.py","--check")
        run(directory,"studies/flow_turns/check_radial.py")
    elif args.replay:
        replay(arg,directory)
    elif arg=="assess":
        # Copy raw trajectories only. Tabulated scalar spectral measures are used
        # to draw the radial curves; every trajectory-based error is computed anew.
        for src in REF.glob("*/*"):
            if src.suffix==".npz" or src.parent.name=="radial_measure":
                shutil.copyfile(src,directory/src.relative_to(REF))
        metrics(directory)
    else:
        for topic in TOPICS if arg=="all" else [arg]:
            calculate(topic,directory,workers=args.workers,reuse=arg=="all")
        if arg=="all": metrics(directory, evaluated=True)
    if args.plots and arg!="late-reversals":
        from studies.plots.render import render
        render(directory, [REVERSALS[arg][1]] if arg in REVERSALS else None)
    print("Results:",directory)
