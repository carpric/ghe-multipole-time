"""Fourier-in-angle, P1-in-log-radius exterior in the physical temperature."""
from collections import OrderedDict
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import splu

from .layers import basis


def _radial(local, count):
    nodes = np.column_stack((np.arange(count), np.arange(1, count + 1)))
    rows = np.repeat(nodes, 2, axis=1).ravel()
    cols = np.tile(nodes, (1, 2)).ravel()
    mat = sparse.coo_matrix((local.ravel(), (rows, cols)), shape=(count + 1, count + 1))
    return mat.tocsr()[:-1, :-1]


def _sparse(values):
    values[np.abs(values) < 1.e-13] = 0
    return sparse.csr_matrix(values)


class Ground:
    def __init__(self, order, rings, radius, dt):
        if rings < 2 or radius <= 1 or dt <= 0:
            raise ValueError("The annulus requires at least two intervals, R > 1 and dt > 0.")
        self.order, self.width, self.dt = order, 2 * order + 1, dt
        self.logr = np.linspace(0, np.log(radius), rings + 1)
        h = self.logr[1]
        xi, quad = leggauss(4)
        shape = np.column_stack(((1 - xi) / 2, (1 + xi) / 2))
        slope = np.broadcast_to(np.array([-1., 1.]) / h, shape.shape)
        z = self.logr[:-1, None] + h * (1 + xi) / 2
        def assemble(coeff, left, right):
            local = np.einsum("eq,qi,qj,q->eij", coeff, left, right, quad * h / 2)
            return _radial(local, rings)
        one = np.ones_like(z)
        m = assemble(np.exp(2*z), shape, shape)
        k = assemble(one, slope, slope)
        p = assemble(one, shape, shape)
        c = assemble(2*np.sinh(z), shape, slope)
        s = assemble(2*np.cosh(z), shape, shape)
        width = self.width
        identity = sparse.eye(width, format="csr")
        modes = np.repeat(np.arange(order + 1), 2)[1:]
        self.mass_step = sparse.kron(m / dt, identity, format="csr")
        self.base = (self.mass_step + sparse.kron(k, identity)
                     + sparse.kron(p, sparse.diags(modes.astype(float)**2))).tocsr()
        ang = np.arange(4 * width + 4) * (2*np.pi / (4 * width + 4))
        fourier = basis(ang, order)
        derivative = np.zeros_like(fourier)
        for mode in range(1, order + 1):
            derivative[:, 2*mode-1] = -mode * fourier[:, 2*mode]
            derivative[:, 2*mode] = mode * fourier[:, 2*mode-1]
        def drift(radial, azimuth):
            angular_r = _sparse(fourier.T @ (radial[:, None] * fourier) / len(ang))
            angular_t = _sparse(fourier.T @ (azimuth[:, None] * derivative) / len(ang))
            adv = sparse.kron(c, angular_r) + sparse.kron(s, angular_t)
            return ((adv - adv.T) / 2).tocsr()
        self.dx = drift(np.cos(ang), -np.sin(ang))
        self.dy = drift(np.sin(ang), np.cos(ang))
        self._cache = OrderedDict()

    def factor(self, velocity):
        key = tuple(velocity)
        if key not in self._cache:
            a = self.base + key[0] * self.dx + key[1] * self.dy
            w = self.width
            lu = splu(a[w:, w:].tocsc())
            coupling = lu.solve(a[w:, :w].toarray())
            edge = a[:w, w:]
            schur = a[:w, :w].toarray() - edge @ coupling
            self._cache[key] = (lu, coupling, edge, schur)
            if len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]

    def evaluate(self, state, radius, angle):
        radius, angle = np.broadcast_arrays(radius, angle)
        if np.any(radius < 1) or np.any(radius > np.exp(self.logr[-1]) * (1 + 1.e-12)):
            raise ValueError("Ground probes must lie in the computed annulus.")
        z = np.log(radius.ravel())
        k = np.clip(np.searchsorted(self.logr, z, side="right") - 1, 0, len(self.logr)-2)
        fraction = ((z - self.logr[k]) / (self.logr[k+1] - self.logr[k]))[:, None]
        values = np.vstack((state.reshape(-1, self.width), np.zeros(self.width)))
        coef = values[k] * (1 - fraction) + values[k+1] * fraction
        return np.sum(coef * basis(angle.ravel(), self.order), axis=1).reshape(radius.shape)
