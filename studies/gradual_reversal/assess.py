"""Evaluate all resolved histories at common times, with the smooth FE as reference."""

import csv
import numpy as np
from paths import RESULTS_ROOT
from inputs import out, OBS, SNAPS, REGIONS, schedule, speed


def read(path):
    with np.load(path) as z:
        data = dict(z)
    for key, times in [("t", OBS), ("snap", SNAPS)]:
        np.testing.assert_array_equal(data[key], times)
    for key in ("ret", "flux", "plume"):
        assert np.isfinite(data[key]).all()
    return data


def rel(a, b):
    return 100 * np.linalg.norm(a - b) / np.linalg.norm(b)


def history(a, b, key, left, right):
    keep = (OBS >= left) & (OBS <= right)

    def square(x):
        return np.trapezoid(np.square(x[keep]).reshape(keep.sum(), -1).mean(1), OBS[keep])

    return 100 * np.sqrt(square(a[key] - b[key]) / square(b[key]))


def curves(name, cols, x):
    np.savetxt(out / "data" / (name + ".dat"), np.array(x), header=cols, fmt="%.10g", comments="")


def main():
    (out / "data").mkdir(exist_ok=True)
    regions = {}
    i = 0
    for k, (x, y) in REGIONS.items():
        regions[k] = slice(i, i + len(x))
        i += len(x)
    finer = read(out / "fe-extra-ramp.npz")
    coarse = read(out / "fe-fine-ramp.npz")
    models = {
        (n, l): read(out / f"ramp-{n}-{l}.npz") for n in [2, 4, 8, 16] for l in ["fine", "extra"]
    }
    m = models[16, "extra"]
    with (out / "resolution.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "quantity",
                "intervals",
                "max_projection",
                "max_edge",
                "max_order",
                "power_defect",
                "interface_defect",
            ]
        )
        for (n, l), z in models.items():
            assert len(z["angular"]) == n + 4
            assert max(z["projection_errors"]) < {"fine": 2e-8, "extra": 2e-10}[l]
            w.writerow(
                [
                    l,
                    n,
                    max(z["projection_errors"]),
                    max(z["overlap_edge"]),
                    max(z["angular"]),
                    z["energy"],
                    z["interface"],
                ]
            )
        for l, z in [("FE-fine", coarse), ("FE-extra", finer)]:
            w.writerow([l, "", "", "", "", z["balance"], ""])
    pairs = [(f"{l}-{n}", "FE-extra", z, finer) for (n, l), z in models.items()]
    pairs += [("FE-fine", "FE-extra", coarse, finer)]
    pairs += [
        (f"fine-{n}", f"extra-{n}", models[n, "fine"], models[n, "extra"]) for n in [2, 4, 8, 16]
    ]
    pairs += [(f"extra-{n}", "extra-16", models[n, "extra"], m) for n in [2, 4, 8]]
    with (out / "errors.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test", "reference", "observable", "start", "end", "relative_RMS_percent"])
        for name, ref, a, b in pairs:
            for key in ["ret", "flux"]:
                for l, r in [(4, 6), (6, 100), (4, 100), (0, 100)]:
                    w.writerow([name, ref, key, l, r, history(a, b, key, l, r)])
            for t in [5, 6, 7, 10, 20, 100]:
                for key in ["local", "reverse-near", "reverse-far"]:
                    k = np.flatnonzero(SNAPS == t)[0]
                    x, y = (z["plume"][k, regions[key]] for z in [a, b])
                    if np.sqrt(np.mean(y**2)) > 1e-7:
                        w.writerow([name, ref, key, t, t, rel(x, y)])
    plot(m, finer)
    convergence(models, regions["local"])
    # The table separates approximation of velocity from joint solver refinement.
    j = np.flatnonzero(SNAPS == 6)[0]

    def table_row(title, a, b):
        row = [history(a, b, k, 4, 6) for k in ("ret", "flux")]
        row.append(rel(a["plume"][j, regions["local"]], b["plume"][j, regions["local"]]))
        return title + " & " + " & ".join(f"{value:#.3g}" for value in row) + r" \\"

    rows = [table_row(str(n), models[n, "extra"], finer) for n in [2, 4, 8, 16]]
    rows += [
        r"\midrule",
        table_row(r"Multipole refinement, $n=16$", models[16, "fine"], m),
        table_row("FE refinement", coarse, finer),
    ]
    rows.append(r"\bottomrule")
    (out / "data" / "gradual-table.tex").write_text("\n".join(rows) + "\n")
    curves(
        "gradual-errors",
        "n ret flux local",
        [
            (
                n,
                history(models[n, "extra"], finer, "ret", 4, 6),
                history(models[n, "extra"], finer, "flux", 4, 6),
                rel(
                    models[n, "extra"]["plume"][j, regions["local"]],
                    finer["plume"][j, regions["local"]],
                ),
            )
            for n in [2, 4, 8, 16]
        ],
    )


def plot(m, finer):
    base = RESULTS_ROOT
    A = read(base / "flow_turns/reverse-extra.npz")
    B = read(base / "directional_reference/fe-extra-reverse.npz")
    east = read(base / "flow_turns/east-uninterrupted-extra.npz")
    east_fe = read(base / "directional_reference/fe-extra-east.npz")
    keep = (OBS >= 4) & (OBS <= 16)
    k = 40 / 2.4

    def series(u, v):
        return (u["ret"] - v["ret"]) * k

    y = np.stack(
        [
            OBS,
            series(m, east),
            series(A, east),
            series(finer, east_fe),
            series(B, east_fe),
            series(m, A),
            series(finer, B),
        ],
        axis=1,
    )
    labels = ("gradual-east", "abrupt-east", "gradual-abrupt")
    with (out / "peaks.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["method", "contrast", "tau_peak", "peak_K", "at_tau_6_K"])
        for method, cols in (("multipoles", (1, 2, 5)), ("FE", (3, 4, 6))):
            for label, j in zip(labels, cols):
                times, values = OBS[OBS >= 4], y[OBS >= 4, j]
                table.writerow(
                    [method, label, times[values.argmax()], values.max(), values[times == 6][0]]
                )
    curves("gradual-returns", "t smooth abrupt smoothFE abruptFE change changeFE", y[keep])
    sparse = keep & (
        (((OBS * 8) % 1 == 0) & (OBS <= 6)) | ((OBS * 2) % 1 == 0) & (OBS > 6) | (OBS == 5.09375)
    )
    sparse &= ~np.isin(OBS, [5.0, 5.125])
    curves("gradual-points", "t changeFE", y[sparse][:, [0, 6]])
    s = schedule(4)
    t = np.linspace(4, 6, 65)
    curves("gradual-speed", "t p", [(x, speed(x)) for x in t])
    curves(
        "gradual-bars",
        "t p",
        [(x + v, p * np.cos(phi)) for x, (p, phi) in s.items() if 4 <= x < 6 for v in (0, 0.5)],
    )


def convergence(models, local):
    """Successive differences on the reversal interval, with the ground at its end."""
    res = []
    for level in ["fine", "extra"]:
        seq = []
        for n in (2, 4, 8, 16):
            z = models[n, level]
            seq.append(dict(ret=z["ret"], flux=z["flux"], ground=z["plume"][SNAPS == 6, local][0]))
        idx = (OBS >= 4) & (OBS <= 6)
        for key in seq[0]:

            def length(a):
                if key == "ground":
                    return np.linalg.norm(a)
                return np.sqrt(
                    np.trapezoid((a[idx] ** 2).reshape(idx.sum(), -1).mean(axis=1), OBS[idx])
                )

            delta = [length(a[key] - b[key]) for a, b in zip(seq, seq[1:])]
            res.append([level, key, *delta, *np.log2(np.array(delta[:-1]) / delta[1:])])
    with open(out / "orders.csv", "w") as f:
        tab = csv.writer(f, lineterminator="\n")
        tab.writerow(["level", "quantity", "d2", "d4", "d8", "p2", "p4"])
        tab.writerows(res)


if __name__ == "__main__":
    main()
