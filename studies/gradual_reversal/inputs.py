"""Physical inputs and observation clock shared by the two independent calculations."""

from pathlib import Path
import sys
import numpy as np
from paths import RESULTS_ROOT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "flow_turns"))
from config import OBS, SNAPS, REGIONS

out = RESULTS_ROOT / HERE.name
out.mkdir(parents=True, exist_ok=True)


def speed(t):
    if t < 1:
        return 0.0
    if t < 3:
        return 0.25
    if t < 4:
        return 1.0
    if t > 6:
        return -1.0
    return -np.tanh(2 * (t - 5)) / np.tanh(2.0)


def schedule(n):
    # Exact mean signed Pe on each equal subinterval. Antisymmetry cancels
    # the net displacement over the transition for every n.
    edges = np.linspace(4.0, 6.0, n + 1)
    H = -np.log(np.cosh(2 * (edges - 5))) / (2 * np.tanh(2.0))
    p = np.diff(H) / np.diff(edges)
    assert abs(p.sum()) < 1e-13
    s = {0.0: (0.0, 0.0), 1.0: (0.25, 0.0), 3.0: (1.0, 0.0)}
    for t, v in zip(edges[:-1], p):
        s[t] = (abs(v), 0.0 if v >= 0 else np.pi)
    s[6.0] = (1.0, np.pi)
    return s


if __name__ == "__main__":
    from scipy.integrate import quad

    for n in (2, 4, 8, 16):
        schedule_n = schedule(n)
        width = 2.0 / n
        for start in np.arange(4, 6, width):
            pe, angle = schedule_n[start]
            average = quad(speed, start, start + width)[0] / width
            np.testing.assert_allclose(pe * np.cos(angle), average, atol=2e-14, rtol=0)
    print("Checked the mean signed velocities by independent quadrature.")
