"""Compare preheating durations separately from the effect of a reversal."""

import argparse
import csv
import numpy as np
from paths import RESULTS_ROOT as base
from line_source import line, paired, SCALE

out = base / "return_comparison"
out.mkdir(exist_ok=True, parents=True)
data = out / "data"
data.mkdir(exist_ok=True)


def solve_late(folder):
    """Advance the same wall equations without the expensive remote plume sampling."""
    from protocol import finite_elements
    import wall

    folder.mkdir(exist_ok=True)
    for turn in (20, 50):
        wall.run(turn, "extra", folder, returns_only=True)
        finite_elements(turn, "extra", folder=folder)


def histories(turn, method, folder):
    """Return lags and temperatures, retaining the full clock for the paired contrast."""
    late = base / "late_reversals"
    if method == "spectral":
        if turn == 5:
            a, b = [base / "flow_turns" / f"{c}-extra.npz" for c in ("reverse", "east")]
        elif folder is None:
            a, b = late / f"model-extra-{turn}.npz", late / f"control-{turn}.npz"
        else:
            a, b = [folder / f"{c}-extra-{turn}.npz" for c in ("reverse", "continuous")]
    else:
        b = base / "directional_reference/fe-extra-east.npz"
        a = (
            b.with_name("fe-extra-reverse.npz")
            if turn == 5
            else (folder or late) / f"fe-extra-{turn}.npz"
        )
    with np.load(a) as rev, np.load(b) as ctrl:
        t, i, j = np.intersect1d(rev["t"], ctrl["t"], return_indices=True)
        switched = rev["ret"] * SCALE
        east = ctrl["east" if "east" in ctrl else "ret"][j] * SCALE
        assert np.max(abs(switched[i][t <= turn] - east[t <= turn])) < 2e-5
        assert turn in t and t[-1] == 100
        sel = t >= turn
        return (rev["t"] - turn, switched), (t[sel] - turn, switched[i][sel], east[sel])


def common(p, q):
    lag, i, j = np.intersect1d(p[0], q[0], return_indices=True)
    keep = lag >= 0
    return lag[keep], p[1][i[keep]], q[1][j[keep]]


def comparisons(folder):
    by_turn = {}
    with (out / "east-controls.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "tau_star", "lag", "reversed_K", "east_K", "increment_K"])
        for method in ("spectral", "FE"):
            full = {}
            for turn in (5, 20, 50):
                full[turn], (u, r, e) = histories(turn, method, folder)
                by_turn[turn, method] = u, r - e
                if turn != 5:
                    w.writerows((method, turn, *row) for row in zip(u, r, e, r - e))
            u, r50, r20 = common(full[50], full[20])
            by_turn["difference", method] = u, r50 - r20
    for turn in (5, 20, 50, "difference"):
        u, m, f = common(by_turn[turn, "spectral"], by_turn[turn, "FE"])
        if turn == "difference":
            coarse, mls = [paired(u, n) for n in (64, 128)]
        else:
            coarse, mls = [line(turn, u, -1, n) - line(turn, u, 1, n) for n in (64, 128)]
            assert min(mls[u >= 0.25]) >= -1e-12
        assert np.max(abs(mls - coarse)) < 1e-8
        yield turn, u, m, f, mls


def check_mean():
    """Independent angular quadrature for the scaled Bessel integral."""
    for turn in (5, 20, 50):
        u = np.array([0, 0.125, 2.625, 6, 7, 29.5, 50.0])
        for sign in (-1, 1):
            np.testing.assert_allclose(
                line(turn, u, sign, 64), line(turn, u, sign, 64, True), rtol=0, atol=1e-11
            )


def analyze(folder=None):
    check_mean()
    marks = [0, 0.5, 1, 1.5, 2, 2.5, 3.5, 4.5, 6, 7, 9, 12, 15, 19, 24, 29.5, 35, 40, 45, 50]
    with (out / "peaks.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["comparison", "method", "peak_lag", "peak_K", "at_lag_29.5_K", "final_K"])
        for turn, u, m, f, mls in comparisons(folder):
            for name, v in [("multipole", m), ("FE", f), ("line", mls)]:
                table.writerow([turn, name, u[v.argmax()], v.max(), v[u == 29.5][0], v[-1]])
            np.savetxt(
                out / f"line-{turn}.csv",
                np.c_[u, m, f, mls],
                delimiter=",",
                header="lag,multipole,FE,line",
                comments="",
                fmt="%.13g",
            )
            if turn == "difference":
                np.savetxt(
                    data / "line-paired.dat",
                    np.c_[u, mls],
                    header="u line",
                    comments="",
                    fmt="%.11g",
                )
            else:
                np.savetxt(
                    data / f"line-{turn}.dat",
                    np.c_[u, m, f, mls][u <= 50],
                    header="u model fe line",
                    comments="",
                    fmt="%.11g",
                )
                np.savetxt(
                    data / f"line-{turn}-fe.dat",
                    np.c_[u, f][np.isin(u, marks)],
                    header="u fe",
                    comments="",
                    fmt="%.11g",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve-late", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_mean()
        print("Checked the line-source mean by angular integration.")
        raise SystemExit(0)
    folder = None
    if args.solve_late:
        folder = out / "histories"
        solve_late(folder)
    analyze(folder)
