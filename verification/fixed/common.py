"""Prescribed circuits, observation arcs and independent probe coordinates."""
from paths import RESULTS_ROOT

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
import oblique_u as oblique
import many_pipes as many
from tdmultipole.circuit import LinearCircuit

OUT = RESULTS_ROOT/'fixed_reference'
OUT.mkdir(parents=True,exist_ok=True)
TIMES = np.array([0.25, 0.5, 1, 2, 4, 6, 10, 20, 50, 100])
RADII = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 48.0, 64.0, 80.0])


def probes(pe):
    # A single radius per arc permits direct comparison of the angular plume profile.
    r, y = np.array(
        [
            (r, y)
            for r in RADII
            for y in [
                -6.0,
                -4.0,
                -3.0,
                -2.0,
                -1.0,
                -0.5,
                0.0,
                0.5,
                1.0,
                2.0,
                3.0,
                4.0,
                6.0,
            ]
            if abs(y) <= 0.8 * r
        ]
    ).T
    x = (1 if pe >= 0 else -1) * np.sqrt(r * r - y * y)
    return r, x, y


def inputs(pipes):
    if pipes == 2:
        return oblique.PIPES, oblique.D, oblique.LAM, oblique.BETA
    if pipes == 3:
        from tdmultipole import Circle

        angles = np.arange(3) * 2 * np.pi / 3
        return (
            [Circle(0.49 * np.cos(t), 0.49 * np.sin(t), 0.15) for t in angles],
            0.85,
            0.7,
            np.full(3, 0.14),
        )
    return many.PIPES, many.D, many.LAM, many.BETA


def label(n, p):
    return f"{n}p-{p:g}"
