"""Common-time, common-probe comparisons after completing the independent solves."""

import csv
import numpy as np
from common import out, OBS, SNAPS, frac, check_state


def read(method, level, case, timings):
    with np.load(out / f"{method}-{level}-{case}.npz") as z:
        assert np.array_equal(z["t"], OBS) and np.array_equal(z["snap"], SNAPS)
        check_state(z["F"], z["Q"], z["flux"], z["field"])
        if method == "spectral":
            assert abs(z["interface"]) < 1e-8
            setup, sampling = float(z["setup"]), float(z["sampling"])
            times = [setup, float(z["seconds"]) - setup - sampling, sampling]
        else:
            assert abs(z["balance"]) < 1e-7
            times = ["", "", ""]
        timings.append([case, method, level, *times, float(z["seconds"])])
        q = z["Q"]
        r = z["F"][:, 2:]
        return dict(
            S=z["F"][:, 0],
            RA=r[:, 0],
            RB=r[:, 1],
            mixed=r @ frac,
            QA=q[:, 0] + q[:, 2],
            QB=q[:, 1] + q[:, 3],
            flux=z["flux"],
            ground=z["field"][-1],
            **{f"Q{i+1}": q[:, i] for i in range(4)},
        )


def norm(x, key):
    if key == "ground":
        return np.sqrt(np.mean(x**2))
    return np.sqrt(np.trapezoid((x**2).reshape(len(OBS), -1).mean(axis=1), OBS) / 100.0)


def save_curve(name, header, x):
    np.savetxt(out / "data" / (name + ".dat"), x, fmt="%.11g", comments="", header=header)


def run():
    (out / "data").mkdir(exist_ok=True)
    tables = {}
    timings = []
    cases = ["reverse", "east"]
    rows = []
    for case in cases:
        d, e, a, b = [
            read(m, l, case, timings) for m in ["spectral", "fe"] for l in ["fine", "extra"]
        ]
        for key in e:
            rows.append(
                (
                    case,
                    key,
                    100 * norm(e[key] - b[key], key) / norm(b[key], key),
                    100 * norm(e[key] - d[key], key) / norm(e[key], key),
                    100 * norm(b[key] - a[key], key) / norm(b[key], key),
                    np.max(abs(e[key] - b[key])),
                )
            )
        tables[case] = [e, b, d, a]
    with open(out / "errors.csv", "w") as f:
        tab = csv.writer(f, lineterminator="\n")
        tab.writerow(
            [
                "case",
                "variable",
                "relative_percent",
                "multipole_change_percent",
                "fe_change_percent",
                "max_abs",
            ]
        )
        tab.writerows(rows)
    with (out / "timings.csv").open("w") as f:
        tab = csv.writer(f, lineterminator="\n")
        tab.writerow(["case", "method", "level", "setup_s", "evolution_s", "sampling_s", "total_s"])
        tab.writerows(timings)
    records = []
    for j, method in enumerate(("multipoles", "fe", "multipoles_coarse", "fe_coarse")):
        r, z = [tables[k][j] for k in cases]
        vals = {k: r[k] - z[k] for k in r if k not in ["ground", "flux"]}
        assert max(abs(vals["mixed"][OBS <= 5])) < 1e-10
        k = ["RA", "RB", "mixed", "QA", "Q1", "Q2", "Q3", "Q4"]
        for i, t in enumerate(OBS):
            records.append([method, t, *[r[v][i] for v in k], *[vals[v][i] for v in k]])
        idx = OBS >= 5
        if method == "fe":
            idx = np.isin(
                OBS,
                [
                    5,
                    5.25,
                    5.5,
                    6,
                    7,
                    8,
                    9,
                    10,
                    11.25,
                    12,
                    14.5,
                    17,
                    20,
                    25,
                    32,
                    40,
                    50,
                    65,
                    80,
                    100,
                ],
            )
        if j < 2:
            save_curve(
                "branches-" + method,
                "t RA RB mix d1 d2 d3 d4 dA",
                np.column_stack(
                    [
                        OBS,
                        r["RA"],
                        r["RB"],
                        r["mixed"],
                        *[100 * vals[v] for v in ["Q1", "Q2", "Q3", "Q4", "QA"]],
                    ]
                )[idx],
            )
    with open(out / "branches.csv", "w") as f:
        tab = csv.writer(f, lineterminator="\n")
        tab.writerow(["method", "tau", *k, *["change_" + v for v in k]])
        tab.writerows(records)


if __name__ == "__main__":
    run()
