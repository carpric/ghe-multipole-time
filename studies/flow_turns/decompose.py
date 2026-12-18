"""Separate pre-turn heating from pipe orientation using two matched bearings."""
import csv
import numpy as np

from controls import CASES, OBS, OUT
from paths import RESULTS_ROOT
from studies.plots import KELVIN_PER_UNIT

COLUMNS = "t total history bearing feTotal feHistory feBearing"
MARKERS = [5.3125, 6, 7.625, 9, 11, 13, 15.5, 19, 23, 29, 37, 47, 61, 80, 99]


def components(case, method):
    with np.load(OUT/f"{case}-{method}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["t"], OBS)
        turn, east, fixed = (data[key] for key in ("turn", "east", "fixed"))
    values = np.column_stack((turn-east, turn-fixed, fixed-east))
    if values.shape != (OBS.size, 3) or not np.isfinite(values).all():
        raise ValueError(f"Invalid return trajectories for {case}, {method}")
    np.testing.assert_allclose(values[OBS <= 5, 0], 0, atol=1e-11)
    np.testing.assert_allclose(values[:, 0], values[:, 1]+values[:, 2], atol=1e-14)
    return values


def summarize(case, method, values):
    total = values[:, 0]
    after = np.flatnonzero(OBS >= 5)
    peak = after[total[after].argmax()]
    crossings = np.flatnonzero((total[:-1] > 0) & (total[1:] <= 0) & (OBS[:-1] >= OBS[peak]))
    bracket = OBS[crossings[0]:crossings[0]+2] if crossings.size else ("", "")
    return [case, method, OBS[peak], *values[peak], *values[peak]*KELVIN_PER_UNIT,
            *bracket, *values[-1], total[-1]*KELVIN_PER_UNIT]


def compare():
    plot = RESULTS_ROOT/"plot_data"
    plot.mkdir(exist_ok=True)
    checks = []
    with (OUT/"summary.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "method", "peak_time", "peak_total", "peak_history",
                         "peak_bearing", "peak_total_K", "peak_history_K", "peak_bearing_K",
                         "crossing_left", "crossing_right", "final_total", "final_history",
                         "final_bearing", "final_total_K"])
        for case in CASES:
            spec, fe = (components(case, m) for m in ("spectral", "fe"))
            writer.writerow(summarize(case, "spectral", spec))
            writer.writerow(summarize(case, "fe", fe))
            data = np.column_stack((OBS, spec, fe))
            np.savetxt(OUT/f"{case}.dat", data, header=COLUMNS, comments="", fmt="%.12g")
            delta = np.max(abs(spec-fe)[OBS >= 5], axis=0)
            with np.load(OUT/f"{case}-spectral.npz") as s, np.load(OUT/f"{case}-fe.npz") as f:
                checks.append([case, s["angular"][-1], max(s["projection_errors"]),
                               max(s["overlap_edge"]), f["nodes"].item(), *delta])
            print(case, "maximum absolute FE differences (total, history, bearing)", delta)
            if case != "equal":
                data[:, 1:] *= KELVIN_PER_UNIT
                for suffix, mask in [("", OBS >= 5), ("-fe", np.isin(OBS, MARKERS))]:
                    np.savetxt(plot/f"return-{case}{suffix}.dat", data[mask],
                               header=COLUMNS, comments="", fmt="%.9g")

    with (OUT/"checks.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["case", "final_order", "projection_error", "overlap_edge",
                         "fe_nodes", "max_total_diff", "max_history_diff", "max_bearing_diff"])
        writer.writerows(checks)


if __name__ == "__main__":
    compare()
