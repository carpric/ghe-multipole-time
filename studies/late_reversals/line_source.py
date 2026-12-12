"""Circumferential mean of the moving line source for heat released before the switch."""

import numpy as np
from scipy.special import i0e, roots_legendre

SCALE = 40 / 2.4  # Imposed heat per unit length divided by ground conductivity, K


def line(T, lags, sign, n, angle=False):
    """Contribution in kelvin at r=1. Sign is +1 for continuation, -1 for reversal."""
    if T < 3 or sign not in (-1, 1) or np.any(np.asarray(lags) < 0):
        raise ValueError("Expected a turn after startup and nonnegative lags.")
    # s measured backwards from T. Uniform-stream displacement up to T.
    r, w = roots_legendre(n)
    grid = np.unique([0.0, 0.001, 0.004, 0.015, 0.06, 0.25, 1.0, T - 3.0, T - 1.0, float(T)])
    a, b = grid[:-1, None], grid[1:, None]
    s = (a + b + (b - a) * r) / 2
    ds = (b - a) * w / 2
    p = np.minimum(s, T - 3) + 0.25 * np.clip(s - T + 3, 0, 2)
    F = []
    for u in lags:
        age = s + u
        D = p + sign * u
        if angle:
            cos = np.cos(np.arange(64) * (2 * np.pi / 64))
            kernel = np.exp(
                -(1 + D[..., None] ** 2 - 2 * D[..., None] * cos) / (4 * age[..., None])
            ).mean(-1)
        else:
            kernel = np.exp(-((abs(D) - 1) ** 2) / (4 * age)) * i0e(D / (2 * age))
        F.append((ds * kernel / age).sum() * SCALE / (4 * np.pi))
    return np.asarray(F)


def paired(lags, n=128):
    """Return at equal lag, long preheat minus short preheat, both reversed."""
    return line(50, lags, -1, n) - line(20, lags, -1, n)
