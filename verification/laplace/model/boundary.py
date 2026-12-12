"""Transient multipoles coupled to the decaying separated ground resolvent."""

import numpy as np
from scipy.linalg import eigh, schur, solve_banded
from scipy.special import iv, ive, kve


def compact_grid(n):
    x = (1 - np.cos(np.pi * np.arange(n + 1) / n)) / 2
    weights = (-1.0) ** np.arange(n + 1)
    weights[[0, -1]] *= 0.5
    offsets = x[:, None] - x
    np.fill_diagonal(offsets, 1)
    derivative = weights[None, :] / weights[:, None] / offsets
    np.fill_diagonal(derivative, 0)
    derivative -= np.diag(derivative.sum(axis=1))
    return x, derivative


def traces(g, radius, orders):
    n = np.arange(orders + 2)
    z = g * radius
    i, k = ive(n, z), kve(n, z)
    return i[:-1], k[:-1], z * i[1:] / i[:-1] + n[:-1], n[:-1] - z * k[1:] / k[:-1]


class Exterior:
    def __init__(self, pe, m, radial, padding):
        self.m = m
        self.pe = pe
        self.k = pe / 2
        self.orders = np.arange(m[0] - padding, m[-1] + padding + 1)
        difference = self.orders[:, None] - self.orders
        self.a, self.angular = eigh(
            np.diag(self.orders.astype(float) ** 2) - self.k**2 * (np.abs(difference) == 2)
        )
        jump = self.orders[:, None] - m
        self.project = self.angular.T @ (iv(abs(jump), pe) * (-1.0) ** jump)
        self.unproject = iv(abs(jump.T), pe) @ self.angular
        x, self.dx = compact_grid(radial)
        self.x = x
        self.base = x[:, None] ** 2 * (self.dx @ self.dx) + 2 * x[:, None] * self.dx
        self.base += np.diag(0.25 - self.k**2 * x * x)
        self.stable = pe >= 5

    def physical_response(self, p, op):
        """Move the wall gauge inside the operator before taking its matrix function.

        In physical Fourier coordinates the angular operator becomes tridiagonal.
        A unitary radial Schur factorization avoids the exponential conditioning
        of the angular eigenvectors under this similarity transformation.
        """
        n = self.orders
        band = np.zeros((3, len(n)), dtype=complex)
        band[0, 1:] = -self.pe * (n[1:] - 0.5)
        band[2, :-1] = self.pe * (n[:-1] + 0.5)
        diag = n * n - self.pe**2 / 2
        unit = np.eye(len(n))[:, (self.m - self.orders[0])]
        T, Q = schur(op[:-1, :-1], output="complex", check_finite=False)
        forcing = -(Q.conj().T @ op[:-1, -1])
        dim = len(forcing)
        v = np.zeros((dim, len(n) * len(self.m)), dtype=complex)
        for j in range(dim - 1, -1, -1):
            rhs = forcing[j] * unit
            if j + 1 < dim:
                rhs -= (T[j, j + 1 :] @ v[j + 1 :]).reshape(unit.shape)
            band[1] = T[j, j] - diag
            v[j] = solve_banded((1, 1), band, rhs, check_finite=False).ravel()
        derivative = ((self.dx[-1, :-1] @ Q) @ v).reshape(unit.shape) + self.dx[-1, -1] * unit
        dtn = ((p + 0.5) * unit + derivative)[self.m - n[0]]
        return dtn, (Q, v, unit)

    def response(self, s, need_field=True):
        if self.pe == 0:
            g = np.sqrt(s)
            return np.diag(-traces(g, 1, self.m[-1])[3][abs(self.m)]), None
        p = np.sqrt(s + self.k**2)
        # R = exp(-p*(r-1))*U(1/r)/sqrt(r). At x=0 the regular
        # endpoint equation selects the decaying branch at infinity.
        op = self.base + 2 * p * self.dx
        if self.stable:
            return self.physical_response(p, op)
        size = len(self.x) - 1
        matrices = np.broadcast_to(op[:-1, :-1], (len(self.a), size, size)).copy()
        diag = np.arange(size)
        matrices[:, diag, diag] -= self.a[:, None]
        rhs = np.broadcast_to(-op[:-1, -1], (len(self.a), size))
        interior = np.linalg.solve(matrices, rhs[:, :, None])[:, :, 0]
        u = np.column_stack((interior, np.ones(len(interior))))
        z = p + 0.5 + u @ self.dx[-1]
        return (self.unproject * z) @ self.project, u
