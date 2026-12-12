"""Physical Fourier evaluation of the inherited spectral integral for Pe = 1."""

import ctypes
from multiprocessing import get_context
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline
from protocol import cfg, HERE, X, Y, TURNS, plan
from spectral import integrate_panels


def compile_sweep(directory):
    """Build the block sweep against the system LP64 BLAS and LAPACK."""
    library = Path(directory) / "continuation.so"
    link = ["-framework", "Accelerate"] if sys.platform == "darwin" else ["-llapack", "-lblas"]
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-fno-math-errno",
            "-shared",
            "-fPIC",
            str(HERE / "continuation.cpp"),
            "-o",
            str(library),
            *link,
        ],
        check=True,
    )
    return library


def axes(level):
    # Angular order, Taylor degree, start of asymptotic tail, step controls, Gauss order.
    return {
        "fine": (28, 10, 165.0, 1.4, 0.86, 8),
        "extra": (39, 12, 192.0, 1.15, 0.66, 10),
        "audit": (30, 10, 215.0, 1.4, 0.84, 8),
    }[level]


def source(level, work):
    m = axes(level)[0]
    previous = []
    turns, grid_level = ((5, 50), "extra") if level == "audit" else (TURNS, level)
    for turn in turns:
        with np.load(work / f"initial-{grid_level}-{turn}.npz") as f:
            c = np.fft.rfft(f["temp"], axis=1)[:, : m + 1] * 2.0 / f["angle"].size
            c[:, 0] *= 0.5
            # Rotating the flow frame by pi multiplies harmonic m by (-1)^m.
            previous.extend([c, c * (-1.0) ** np.arange(m + 1)])
            r = f["r"]
    return make_interp_spline(r, np.stack(previous, axis=1), k=5, axis=0)


def geometry(level, high, src):
    m, p, R, scale, step, nq = axes(level)
    r = [1.0]
    while r[-1] < R:
        dr = min(step, scale / np.hypot((m + 1) / r[-1], 0.8 + high))
        r.append(r[-1] + dr)
    r = np.array(r)
    h = (r[2:] - r[:-2]) * 0.5
    # Taylor coefficients of the inherited profile interpolated at Chebyshev nodes.
    zz = np.cos((np.arange(p - 1) + 0.5) * np.pi / (p - 1))
    rr = (r[1:-1, None] + h[:, None] * zz[None, :]).clip(1.0, 140.0)
    v = src(rr)
    v[rr >= 140] = 0.0
    poly = (np.linalg.inv(np.vander(zz, increasing=True)) @ v.reshape(len(h), p - 1, -1)).reshape(
        v.shape
    )
    args = []
    for odd in (0, 1):
        n = m + 1 - odd
        cs = np.diag(0.5 * np.ones(n - 1), 1)
        cs += cs.T
        if not odd:
            cs[1, 0] = 1.0
        l, A = np.linalg.eig(cs)
        vals = np.ascontiguousarray(-poly.imag[:, :, :, 1:] if odd else poly.real)
        args.append((odd, n, vals, l, A, np.linalg.inv(A)))
    return r, args


def apply(f, geo, p, s):
    r, args = geo
    fields = []
    for odd, n, v, l, mat, inv in args:
        ex = np.exp(0.5 * (l - np.sqrt(l * l + 4 * s)) * (r[-1] - r[-2]))
        tail = np.asfortranarray((mat * ex) @ inv)
        z = np.zeros((len(r), 4, n), complex)
        ierr = f(
            n,
            4,
            p,
            odd,
            len(r),
            r.ctypes.data,
            s.real,
            s.imag,
            v.ctypes.data,
            tail.ctypes.data,
            z.ctypes.data,
        )
        if ierr or not np.all(np.isfinite(z)):
            raise ArithmeticError((ierr, s))
        fields.append(z)
    return np.concatenate(fields, axis=2)


def lags(level):
    values = []
    for turn in TURNS:
        times = plan(turn, "fine")[2]
        values.extend(times[times > turn] - turn)
    if level == "audit":
        values.extend(cfg.SNAPS[cfg.SNAPS > 5] - 5)
    return np.unique(values)


def blocks(level):
    scale = {"audit": 1.2, "fine": 1.2, "extra": 1.0}[level]
    groups = [
        (0.0, 1.2, 0.06),
        (1.2, 2.4, 0.15),
        (2.4, 4.8, 0.4),
        (4.8, 8.0, 0.8),
        (8.0, 14.0, 1.5),
        (14.0, 22.0, 2.0),
        (22.0, 32.0, 2.5),
    ]
    for lo, hi, step in groups:
        yield np.linspace(lo, hi, round((hi - lo) / (step * scale)) + 1)


def init(level, work, library):
    # Each worker reuses a single interpolant for every group of contour panels.
    global src, solve, lev
    lev = level
    src = source(level, work)
    solve = ctypes.CDLL(str(library)).sweep
    solve.argtypes = (
        [ctypes.c_int] * 5 + [ctypes.c_void_p] + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 3
    )
    solve.restype = ctypes.c_int


def partial(bounds):
    m, p, R, scale, step, nq = axes(lev)
    grid = geometry(lev, bounds[-1], src)
    x, dx = integrate_panels(bounds, nq)
    # Identical outgoing resolvent convention as the decaying Mathieu modes.
    h = x + 1j * (0.555 + 0.15 * x)
    weight = (2 / np.pi) * dx * h * (1 + 0.15j)
    ss = -0.25 - h * h
    u = lags(lev)
    sub = u[ss[0].real * u > -38]
    y = np.zeros((len(sub), len(grid[0]), 4, 2 * m + 1))
    for s, w in zip(ss, weight):
        if len(sub) == 0 or s.real * sub[0] < -38:
            continue
        v = apply(solve, grid, p, s)
        for i, wi in enumerate(w * np.exp(s * sub)):
            if s.real * sub[i] < -38:
                break
            y[i] += wi.real * v.imag + wi.imag * v.real
    # Evaluate only after summation so the interpolation acts on the physical coefficients.
    rr = np.hypot(X, Y)
    theta = np.arctan2(Y, X)
    theta = np.stack([theta, theta - np.pi] * 2)
    ang = np.concatenate(
        [np.cos(theta[:, :, None] * np.arange(m + 1)), np.sin(theta[:, :, None] * np.arange(1, m + 1))],
        axis=-1,
    )
    unique, idx = np.unique(rr, return_inverse=True)
    vals = np.zeros((len(u), 4, len(X)))
    for i in range(len(sub)):
        fi = make_interp_spline(grid[0], y[i], k=5, axis=0)(unique)
        for j in range(4):
            vals[i, j] = np.einsum("ij,ij->i", fi[idx, j], ang[j])
    return vals


def calculate(level, work, workers):
    """Integrate all four thermal histories on identical nodes in a fixed order."""
    jobs = []
    for bounds in blocks(level):
        size = 1 if bounds[0] >= 4.8 else 2
        for k in range(0, len(bounds) - 1, size):
            jobs.append(bounds[k : k + size + 1])
    times = lags(level)
    vals = np.zeros((len(times), 4, len(X)))
    with TemporaryDirectory() as tmp:
        lib = compile_sweep(tmp)
        # Fail in the parent process if the BLAS symbols cannot be loaded.
        ctypes.CDLL(str(lib)).sweep
        with get_context("spawn").Pool(workers, initializer=init, initargs=(level, work, lib)) as pool:
            for block in pool.imap(partial, jobs):
                vals += block
    np.savez_compressed(work / f"inherited-{level}.npz", lags=times, plume=vals)
    print("Inherited field", level, "complete", flush=True)


if __name__ == "__main__":
    calculate(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
