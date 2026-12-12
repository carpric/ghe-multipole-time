"""Open-exterior spectral measure, evaluated independently of the Laplace solver."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq
from scipy.special import hankel1, roots_legendre


@lru_cache(maxsize=1)
def series_library():
    directory = TemporaryDirectory()
    lib = Path(directory.name) / "radial_series.so"
    source = Path(__file__).with_name("radial_series.cpp")
    subprocess.run(["c++", "-O2", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(lib)], check=True)
    function = ctypes.CDLL(str(lib)).radial_wall
    function.argtypes = [ctypes.c_double]*3 + [ctypes.c_int]*2 + [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    function.restype = ctypes.c_int
    return function, directory


class OpenMode:
    def __init__(self, k, a, *, order=24, matching=48):
        self.k, self.a, self.order, self.matching = k, a, order, matching

    def wall(self, h, outgoing):
        storage = (ctypes.c_double * 4)()
        function, _ = series_library()
        if function(self.k, self.a, h, outgoing, self.order, self.matching, storage):
            raise ArithmeticError(f"Radial series failed at k={self.k}, a={self.a}, h={h}")
        return complex(storage[0], storage[1]), complex(storage[2], storage[3])

    def steady(self):
        if self.k == 0:
            return np.sqrt(self.a)
        value, derivative = self.wall(self.k, False)
        return -(derivative/value).real

    def density(self, h):
        """Density d rho / d eta, before dividing by eta^2 for the lifting measure."""
        if self.k == 0:
            return 2/(np.pi**2 * abs(hankel1(np.sqrt(self.a), h))**2)
        value, _ = self.wall(h, True)
        return (1/abs(value))**2 / np.pi

    def poles(self, hmin):
        if self.a >= 0:
            return []
        # Threshold oscillations set the log spacing. Refinement varies both
        # the spacing and the smallest resolved gap.
        upper = np.log(self.k)
        length = upper - np.log(hmin)
        spacing = min(.35, np.pi/(9*np.sqrt(-self.a))) * (24/self.order)
        grid = np.linspace(upper, np.log(hmin), int(np.ceil(length/spacing))+1)
        def evaluate(log_h):
            return self.wall(np.exp(log_h), False)[0].real
        values = [evaluate(x) for x in grid]
        roots = []
        for i in range(1, len(grid)):
            if np.signbit(values[i]) == np.signbit(values[i-1]):
                continue
            root = brentq(evaluate, grid[i], grid[i-1], xtol=3e-14)
            h = np.exp(root)
            delta = 0.00012
            slope = (evaluate(root-2*delta) - 8*evaluate(root-delta)
                     + 8*evaluate(root+delta) - evaluate(root+2*delta))/(12*delta)
            derivative = self.wall(h, False)[1].real
            mass = 2*h*h*derivative/slope
            if mass <= 0:
                raise ArithmeticError("A Dirichlet pole must have positive weight")
            roots.append((h, self.k**2 - h*h, mass))
        return roots

    def quadrature(self, hmin, hmax, nodes):
        # Integrate in log(h) to resolve the threshold and the thermal scales.
        lo, hi = np.log(hmin), np.log(hmax)
        edges = np.linspace(lo, hi, int(np.ceil((hi-lo)/1.75))+1)
        x, w = roots_legendre(nodes)
        widths = np.diff(edges)[:, None]
        h = np.exp((edges[:-1,None] + widths*(1+x)/2).ravel())
        dlog = (widths*w/2).ravel()
        eta = self.k**2 + h*h
        rho = np.array([self.density(v) for v in h])
        return h, eta, rho, 2*h*h*dlog*rho/eta


class WallResponse:
    def __init__(self, mode, hmin=1e-8, hmax=100, nodes=12):
        self.mode = mode
        self.steady = mode.steady()
        self.poles = mode.poles(hmin)
        self.h, self.eta, self.rho, self.weights = mode.quadrature(hmin, hmax, nodes)
        # Exact primitive of the leading small-h Weber density for order zero.
        self.zero_tail = 0.
        if mode.k == 0 and mode.a == 0:
            L = np.log(2/hmin) - np.euler_gamma
            self.zero_tail = 2/np.pi*np.arctan(np.pi/(2*L))

    def step_parts(self, time):
        atoms = sum(mass*np.exp(-eta*time)/eta for _, eta, mass in self.poles)
        continuum = self.weights @ np.exp(-self.eta*time) + self.zero_tail
        return self.steady, atoms, continuum

    def step(self, time):
        return sum(self.step_parts(time))

    def pulse(self, time, width):
        # Apply the history directly; expm1 avoids subtracting two steady fluxes.
        if time < width:
            return self.step(time)
        if time == width:
            raise ValueError("The step-down wall flux is singular at the switch")
        def delay(eta):
            return np.expm1(-eta*width)*np.exp(-eta*(time-width))
        atoms = sum(mass*delay(eta)/eta for _, eta, mass in self.poles)
        return self.weights @ delay(self.eta) + atoms
