"""Compute the two late reversals and the transfer and truncation controls."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from protocol import OUT, LEVELS, TURNS, finite_elements
import field
import wall


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def complete(work, turn, level, name="reverse", *, audit=False):
    """Add the inherited solution once, strictly after the switch."""
    record = load(work / f"{name}-{level}-{turn}.npz")
    mode = "audit" if audit else level
    dataset = load(work / f"inherited-{mode}.npz")
    # Column pairs represent continuation and reversal for each initial condition.
    column = 2 * int(turn == 50) + int(name == "reverse")
    after = record["snap"] > turn
    lag = record["snap"][after] - turn
    ids = np.searchsorted(dataset["lags"], lag)
    np.testing.assert_array_equal(dataset["lags"][ids], lag)
    record["plume"][after] += dataset["plume"][ids, column]
    return record


def extent(work, level, turn):
    initial = load(work / f"initial-{level}-{turn}.npz")
    r, temp, radius = (initial[key] for key in ("r", "temp", "radius"))
    return dict(
        radius=radius, peak_at_26=np.max(abs(temp[r == 26])), peak_beyond=np.max(abs(temp[r >= radius]))
    )


def difference(a, b, turn, keys=("ret", "flux", "plume")):
    for key in ("t", "snap"):
        np.testing.assert_array_equal(a[key], b[key])
    return {key: (a[key] - b[key])[a["snap" if key == "plume" else "t"] > turn] for key in keys}


def assemble(work, early):
    """Keep complete physical fields and compact samples of verification differences."""
    for turn in TURNS:
        for level in LEVELS:
            model = complete(work, turn, level)
            np.savez_compressed(OUT / f"model-{level}-{turn}.npz", **model, **extent(work, level, turn))
        continuous = load(work / f"continuous-extra-{turn}.npz")
        identity = complete(work, turn, "extra", name="identity")
        short = load(work / f"short-radius-extra-{turn}.npz")
        np.testing.assert_array_equal(short["t"], continuous["t"])
        np.savez_compressed(
            OUT / f"control-{turn}.npz",
            t=short["t"],
            east=continuous["ret"],
            short_ret=short["ret"],
            short_flux=short["flux"],
            **difference(identity, continuous, turn),
        )
    # The alternative field calculation starts its asymptotic branch at 215 radii.
    early_delta = difference(complete(work, 5, "extra", audit=True), load(early), 5)
    late_delta = difference(
        complete(work, 50, "extra", audit=True), load(OUT / "model-extra-50.npz"), 50, keys=("plume",)
    )
    np.savez_compressed(
        OUT / "overlap.npz", **early_delta, remote=late_delta["plume"], **extent(work, "extra", 5)
    )


def calculate(work, workers):
    for level in LEVELS:
        for turn in TURNS:
            wall.run(turn, level, work)
        field.calculate(level, work, workers)
    wall.run(5, "extra", work)
    field.calculate("audit", work, workers)
    # The short preheat provides an overlap with the direct angular projection.
    from run import simulate
    from config import OUT as flow_out

    simulate("reverse", "extra")
    assemble(work, flow_out / "reverse-extra.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use one or more processes.")
    with TemporaryDirectory(dir=OUT) as tmp:
        calculate(Path(tmp), args.workers)
    for level in LEVELS:
        for turn in TURNS:
            finite_elements(turn, level)
