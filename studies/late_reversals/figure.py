"""Aligned return histories, geographic fluxes and east and west plume profiles."""

import shutil
from studies.plots.render import typeset
import numpy as np

from line_source import paired, SCALE
from protocol import HERE, OUT, REGIONS, TURNS
from assess import WINDOWS, at, write, assess

DATA = OUT / "data"
HOURS = 0.075**2 / 1.0e-6 / 3600


def curve(name, header, values):
    np.savetxt(DATA / f"late-{name}.dat", values, fmt="%.11g", header=header, comments="")


def centerline(record, k, side):
    """Join the two probe windows at 24 radii with no duplicate point."""
    ids = at(record["snap"], [k, 100])
    arrays = []
    for zone in ("near", "far"):
        group = f"{side}-{zone}"
        x, y = REGIONS[group]
        use = abs(y) < 1.0e-9
        if zone == "near":
            use &= abs(x) < 24.0
        arrays.append(np.column_stack((x[use], record["plume"][ids, WINDOWS[group]][:, use].T)))
    a = np.vstack(arrays)
    return a[np.argsort(a[:, 0])]


def profiles(k, a, b):
    u = a["t"] - k
    hist = np.column_stack((u, a["ret"], b["ret"]))
    curve(f"ret-{k}", "u F FE", hist[u >= 0])
    marks = (
        [0, 2, 4, 6, 9, 12, 16, 20, 25, 30, 36, 44, 52, 60, 70, 80]
        if k == 20
        else [1, 3, 7, 11, 15, 19, 24, 29.5, 34, 39, 44, 50]
    )
    curve(f"ret-{k}-fe", "u F FE", hist[at(u, marks)])
    angles = np.linspace(0.0, 360.0, 97)
    coeff = [v["flux"][at(v["t"], [k, k + 1])].T for v in (a, b)]
    wall = np.column_stack((angles, *[np.vstack((c, c[:1])) for c in coeff]))
    curve(f"wall-{k}", "phi at after atFE afterFE", wall)
    curve(f"wall-{k}-fe", "phi at after atFE afterFE", wall[::5])
    for side in ("east", "reverse"):
        av, bv = centerline(a, k, side), centerline(b, k, side)
        np.testing.assert_array_equal(av[:, 0], bv[:, 0])
        arr = np.column_stack((av, bv[:, 1:]))
        curve(f"{side}-{k}", "x at end atFE endFE", arr)
        xx = abs(av[:, 0])
        curve(f"{side}-{k}-fe", "x at end atFE endFE", arr[(xx == 3) | (xx == 6) | (xx % 10 == 0)])
    for label, rec in zip(("multipoles", "FE"), (a, b)):
        x = centerline(rec, k, "east")
        i, j = at(rec["t"], [k, k + 1])
        yield dict(
            turn=k,
            method=label,
            theta40=x[at(x[:, 0], 40.0), 1],
            pre_west=rec["flux"][i, 48],
            after_west=rec["flux"][j, 48],
            pre_east=rec["flux"][i, 0],
            after_east=rec["flux"][j, 0],
        )


def contrasts(runs):
    lags = np.intersect1d(runs[20][0]["t"] - 20, runs[50][0]["t"] - 50)
    lags = lags[lags >= 0]

    def values(k, j):
        v = runs[k][j]
        return v["ret"][at(v["t"] - k, lags)]

    arr = np.column_stack([SCALE * (values(50, j) - values(20, j)) for j in range(4)])
    curves = np.column_stack((lags, arr))
    header = "u dT fe modelFine feFine"
    curve("difference", header, curves)
    np.savetxt(
        DATA / "line-paired.dat",
        np.c_[lags, paired(lags)],
        header="u line",
        comments="",
        fmt="%.11g",
    )
    marks = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29.5, 32, 35, 38, 41, 44, 47, 50]
    curve("difference-fe", header, curves[at(lags, marks)])
    write("matched-lags", [dict(zip(header.split(), row)) for row in curves])
    peak = arr.argmax(axis=0)
    summary = []
    for j, method in enumerate(("multipoles", "FE")):
        u = lags[peak[j]]
        summary.append(
            dict(
                method=method,
                start_K=arr[0, j],
                peak_K=arr[peak[j], j],
                peak_lag=u,
                peak_hours=u * HOURS,
                end_K=arr[-1, j],
                max_difference_K=np.max(abs(arr[:, 0] - arr[:, 1])),
            )
        )
    write("contrast", summary)
    print(
        "Maximum return contrast (K) and lag:",
        [(float(s["peak_K"]), float(s["peak_lag"])) for s in summary],
    )
    u, value = lags[peak[0]], arr[peak[0], 0]
    labels = dict(
        peaklag=u,
        peakvalue=f"{value:.3f}",
        labelheight=f"{value - 0.074:.3f}",
        markerbottom=f"{value - 0.065:.3f}",
        markertop=f"{value - 0.024:.3f}",
    )
    (DATA / "peak.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{v}}}\n" for key, v in labels.items())
    )
    return u, value


def plot(runs):
    DATA.mkdir(exist_ok=True)
    write("geographic-checks", [row for k in TURNS for row in profiles(k, *runs[k][:2])])
    peak = contrasts(runs)
    source = OUT / "late-reversals.tex"
    shutil.copyfile(HERE / source.name, source)
    if not typeset(source):
        from preview import draw

        draw(OUT, peak)
        print("Used Matplotlib. Editable PGFPlots source and data are also available.")
    print("Reversal comparison:", OUT / "late-reversals.pdf")


if __name__ == "__main__":
    plot(assess())
