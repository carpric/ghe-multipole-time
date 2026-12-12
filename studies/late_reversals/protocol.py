"""Single U-tube with two durations of eastward groundwater flow."""

from pathlib import Path
import sys
import numpy as np

from paths import RESULTS_ROOT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "flow_turns"))
import config as cfg
from design import REGIONS, UNEQUAL, X, Y

OUT = RESULTS_ROOT / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
TURNS = (20, 50)
LEVELS = ("fine", "extra")


def plan(turn, level, *, spectral=False):
    """Resolve the switch on two graded grids and compare at common observations."""
    if turn == 5:
        return cfg.grid(level), cfg.OBS, cfg.SNAPS
    mult = {"fine": 2, "extra": 4}[level]
    offsets = [0.0]
    for a, b, h in [
        (0, 1 / 32, 1 / 1024),
        (1 / 32, 1 / 16, 1 / 256),
        (1 / 16, 1 / 8, 1 / 128),
        (1 / 8, 1 / 4, 1 / 64),
        (1 / 4, 1, 1 / 32),
        (1, 3, 1 / 8),
    ]:
        offsets.extend(a + np.arange(1, round((b - a) * mult / h) + 1) * h / mult)
    grid = np.unique(np.r_[cfg.grid(level), turn + np.array(offsets)])
    snap = np.unique(
        np.r_[
            cfg.SNAPS,
            turn + np.array([0, 1 / 32, 1 / 8, 1 / 4, 1 / 2, 1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50]),
        ]
    )
    obs = np.unique(
        np.r_[
            cfg.OBS,
            snap,
            turn + np.arange(33) / 1024,
            turn + np.arange(33) / 32,
            turn + np.arange(8, 25) / 8,
        ]
    )
    if spectral:
        # Pair the first post-turn panel with the contour cutoff at x = 80.
        def restrict(t, dt):
            u = t - turn
            return t[(u <= 0) | (u > 1 / 8) | (u % dt == 0)]

        grid = restrict(grid, 1 / (64 * mult))
        obs = restrict(obs, 1 / 128)
    assert np.all(np.isin(obs, grid)) and np.all(np.isin(snap, obs))
    return grid, obs, snap


def finite_elements(turn, level, *, folder=OUT):
    """Independent integration on a stationary mesh in geographic coordinates."""
    from solve import fe_run

    def velocity(t, case):
        pe = 0.0 if t < 1 else 0.25 if t < 3 else 1.0
        return pe, 0.0 if t < turn else np.pi

    fe_run(
        level,
        orders=[str(turn)],
        velocity=velocity,
        switches=(1.0, 3.0, turn),
        folder=folder,
        sampling=plan(turn, level),
    )
