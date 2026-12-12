"""Compare spectral and FE trajectories at matched observation times and geographic angles."""

import csv
import numpy as np

from protocol import OUT, REGIONS, TURNS, LEVELS, plan
from wall import select_short


WINDOWS = {}
start = 0
for name, (x, y) in REGIONS.items():
    WINDOWS[name] = slice(start, start + len(x))
    start += len(x)


def read(name):
    with np.load(OUT / f"{name}.npz", allow_pickle=False) as record:
        return dict(record)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def at(axis, points):
    ids = np.searchsorted(axis, points)
    np.testing.assert_array_equal(axis[ids], points)
    return ids


def records(turn):
    """Use the same observations for both FE and spectral resolutions."""
    times, snaps = plan(turn, "extra", spectral=True)[1:]
    data = []
    for level in reversed(LEVELS):
        for method in ("model", "fe"):
            v = read(f"{method}-{level}-{turn}")
            ids = at(v["t"], times)
            np.testing.assert_array_equal(v["snap"], snaps)
            for key in ("ret", "flux"):
                v[key] = v[key][ids]
            v["t"] = times
            for key in ("ret", "flux", "plume"):
                if not np.isfinite(v[key]).all():
                    raise ArithmeticError(f"Nonfinite {method} {key}")
            if method == "fe" and v["balance"] >= 1e-7:
                raise ArithmeticError("FE heat balance")
            data.append(v)
    return data


def rms(x):
    return np.sqrt(np.mean(x * x))


def norm(t, v):
    mean_square = np.mean(v.reshape(len(t), -1) ** 2, axis=1)
    return np.sqrt(np.trapezoid(mean_square, x=t) / (t[-1] - t[0]))


def compare(q, a, b, ac, bc):
    signal = q(b)
    delta = q(a - b)

    def relative(value):
        return 100 * value / signal if signal >= 1.0e-6 else ""

    return dict(
        ref_rms=signal,
        rmse=delta,
        pct=relative(delta),
        peak_abs=np.max(abs(a - b)),
        fe_change=q(bc - b),
        model_change=q(ac - a),
        fe_change_pct=relative(q(bc - b)),
        model_change_pct=relative(q(ac - a)),
    )


def transfer(turn, level, model, fe=None):
    def growth(offset):
        return (0.5 + offset) ** 2 / (1 - 0.15**2) - 0.25

    short = select_short(1.0, turn - 3)
    row = dict(
        turn=turn,
        level=level,
        preheat_at_unit_Pe=turn - 3,
        contour_height=1.8 if short else 0.555,
        max_log_amplification=(turn - 3) * growth(1.3 if short else 0.055),
        log_amplification_at_height_1p8=(turn - 3) * growth(1.3),
        radius=model["radius"].item(),
        peak_at_26=model["peak_at_26"].item(),
        peak_beyond=model["peak_beyond"].item(),
    )
    if fe is not None:
        row.update(nodes=fe["nodes"].item(), fe_balance=fe["balance"].item())
    return row


def control(turn, kind, key, delta):
    return dict(turn=turn, comparison=kind, observable=key, peak_abs=np.max(abs(delta)), rms=rms(delta))


def assess():
    histories, maps, checks, integrated, obs, events, transfers, limits = [], [], [], [], [], [], [], []
    runs = {}
    for k in TURNS:
        data = runs[k] = records(k)
        model, f, nc, fc = data
        cont = read(f"control-{k}")
        t = model["t"]
        sn = model["snap"]
        np.testing.assert_array_equal(cont["t"], t)
        cut = {key: cont["short_" + key] for key in ("ret", "flux")}
        for key, tol in [("ret", 1e-6), ("flux", 1e-5), ("plume", 1e-6)]:
            np.testing.assert_allclose(cont[key], 0, atol=tol, rtol=0)
            checks.append(control(k, "identity", key, cont[key]))
        transfers.extend([transfer(k, "fine", nc, fc), transfer(k, "extra", model, f)])
        post = {}
        for key in ("ret", "flux"):
            for name, interval in [("full", (0, 100)), ("switch", (k, k + 1)), ("post", (k, 100))]:
                mask = (t >= interval[0]) & (t <= interval[1])

                def measure(v):
                    return norm(t[mask], v)

                vals = [z[key][mask] for z in data]
                row = dict(
                    turn=k,
                    observable=key,
                    window=name,
                    **compare(measure, *vals),
                    pct_with_radius26=100 * measure(cut[key][mask] - vals[1]) / measure(vals[1]),
                )
                histories.append(row)
                if name == "post":
                    post[key] = row
        for region in ("local", "reverse-near", "reverse-far", "east-near", "east-far"):
            for j, instant in enumerate(sn):
                vals = [z["plume"][j, WINDOWS[region]] for z in data]
                maps.append(
                    dict(turn=k, region=region, t=instant, lag=instant - k, **compare(rms, *vals))
                )
            keep = sn >= k
            vals = [z["plume"][keep, WINDOWS[region]] for z in data]
            integrated.append(dict(turn=k, region=region, **compare(lambda v: norm(sn[keep], v), *vals)))
        for i, ti in enumerate(t):
            obs.append(
                dict(
                    turn=k,
                    t=ti,
                    model=model["ret"][i],
                    fe=f["ret"][i],
                    radius26=cut["ret"][i],
                    east=cont["east"][i],
                    model_flux_rms=rms(model["flux"][i]),
                    fe_flux_rms=rms(f["flux"][i]),
                    flux_rmse=rms(model["flux"][i] - f["flux"][i]),
                )
            )
        i = at(t, k)
        for name, v in [("model", model), ("FE", f), ("radius26", cut)]:
            j = i + np.argmax(v["ret"][i:])
            events.append(
                dict(
                    turn=k,
                    method=name,
                    at_switch=v["ret"][i],
                    peak=v["ret"][j],
                    t_peak=t[j],
                    peak_rise=v["ret"][j] - v["ret"][i],
                    end=v["ret"][-1],
                )
            )
        for radius, v, key in [(26.0, cut, "pct_with_radius26"), (model["radius"].item(), model, "pct")]:
            limits.append(
                dict(
                    turn=k,
                    radius=radius,
                    peak=np.max(v["ret"][i:]),
                    end=v["ret"][-1],
                    return_pct=post["ret"][key],
                    flux_pct=post["flux"][key],
                )
            )
    overlap = read("overlap")
    for key in ("ret", "flux", "plume"):
        checks.append(control(5, "direct_angular_projection", key, overlap[key]))
    checks.append(control(50, "alternate_field", "plume", overlap["remote"]))
    write("transfer", transfers[::-1] + [transfer(5, "extra", overlap)])
    for name, rows in [
        ("histories", histories),
        ("maps", maps),
        ("controls", checks),
        ("spacetime", integrated),
        ("observations", obs),
        ("events", events),
        ("truncation", limits),
    ]:
        write(name, rows)
    return runs
