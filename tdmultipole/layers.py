"""Causal Fourier single layers on circular boundaries in two-dimensional diffusion."""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import exp1, ive


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


def basis(angle, order):
    """Real Fourier basis orthonormal under d(angle)/(2*pi)."""
    angle = np.atleast_1d(angle)
    cols = [np.ones_like(angle)]
    for m in range(1, order + 1):
        cols.extend((np.sqrt(2) * np.cos(m * angle), np.sqrt(2) * np.sin(m * angle)))
    return np.column_stack(cols)


def _scaled_bessel(modes, argument):
    out = ive(modes, argument)
    bad = ~np.isfinite(out)
    if np.any(bad):
        m, z = np.broadcast_arrays(modes, argument)
        if np.any(z[bad] < 100*(m[bad].astype(float)+1)**2):
            raise FloatingPointError("Unresolved scaled Bessel function at this order and lag.")
        mu = 4*m[bad].astype(float)**2
        u = 8*z[bad]
        out[bad] = (1 - (mu-1)/u + (mu-1)*(mu-9)/(2*u*u)) / np.sqrt(2*np.pi*z[bad])
    return out


def self_panels(radius, diffusivity, order, dt, count, interior):
    """Integrated self trace and outward radial derivative, observed on one side."""
    modes = np.repeat(np.arange(order + 1), 2)[1:]
    end = np.arange(1, count + 1) * dt
    upper = np.sqrt(end)
    lower = np.r_[0., upper[:-1]]
    nodes, weights = leggauss(20)
    root = (upper + lower)[:, None] / 2 + (upper - lower)[:, None] * nodes / 2
    lag = root * root
    arg = radius**2 / (2 * diffusivity * lag)
    bessel = _scaled_bessel(modes, arg[:, :, None])
    trace = np.einsum("tqm,tq,q,t->tm", bessel, radius / (diffusivity * root),
                      weights, (upper - lower) / 2)
    cumulative = -_scaled_bessel(modes, radius**2 / (2 * diffusivity * end[:, None])) / (2 * diffusivity)
    deriv = np.diff(cumulative, axis=0, prepend=np.zeros_like(cumulative[:1]))
    deriv[0] += (1 if interior else -1) / (2 * diffusivity)
    return trace, deriv


class Layers:
    """Panel influence matrices. Pipes precede the outer grout circle."""
    def __init__(self, pipes, diffusivity, order, dt, count, quadrature=None):
        if order < 0 or min(diffusivity, dt, count) <= 0:
            raise ValueError("Positive diffusivity, step and panel count are required.")
        pipes = self.pipes = tuple(pipes)
        if not pipes:
            raise ValueError("At least one pipe is required.")
        for i, c in enumerate(pipes):
            if c.radius <= 0 or np.hypot(c.x, c.y) + c.radius >= 1:
                raise ValueError("Each pipe must have positive clearance from the wall.")
            for p in pipes[:i]:
                if np.hypot(p.x - c.x, p.y - c.y) <= p.radius + c.radius:
                    raise ValueError("Pipe circles must be disjoint.")
        self.dt, self.count, self.order = dt, count, order
        self.width = 2 * order + 1
        circles = (*pipes, Circle(0., 0., 1.))
        size = self.width * len(circles)
        self.trace = np.zeros((count, size, size))
        self.deriv = np.zeros_like(self.trace)
        nq = quadrature or max(48, 6 * (order + 1))
        if nq <= 2 * order:
            raise ValueError("Angular quadrature must resolve the retained harmonics.")
        angles = np.arange(nq) * (2 * np.pi / nq)
        normal = np.column_stack((np.cos(angles), np.sin(angles)))
        fourier = basis(angles, order)
        points = [np.array([c.x, c.y]) + c.radius * normal for c in circles]
        w = self.width
        for i, target in enumerate(circles):
            idx = np.arange(i * w, (i + 1) * w)
            local_trace, local_deriv = self_panels(target.radius, diffusivity, order,
                                                  dt, count, i == len(pipes))
            self.trace[:, idx, idx] = local_trace
            self.deriv[:, idx, idx] = local_deriv
            for j, source in enumerate(circles):
                if j == i:
                    continue
                delta = points[i][:, None, :] - points[j][None, :, :]
                dist2 = np.sum(delta**2, axis=-1)
                dot = np.einsum("ija,ia->ij", delta, normal)
                src = fourier * (2 * np.pi * source.radius / nq)
                proj = fourier.T / nq
                prev_t = np.zeros((w, w))
                prev_d = np.zeros((w, w))
                block = (slice(i*w, (i+1)*w), slice(j*w, (j+1)*w))
                for n0 in range(0, count, 24):
                    steps = np.arange(n0 + 1, min(count, n0 + 24) + 1)
                    arg = dist2[None, :, :] / (4 * diffusivity * dt * steps[:, None, None])
                    cumulative_t = (proj @ exp1(arg) @ src) / (4 * np.pi * diffusivity)
                    cumulative_d = (proj @ (np.exp(-arg) * (dot / dist2)) @ src
                                    ) / (-2 * np.pi * diffusivity)
                    selection = (slice(n0, n0 + len(steps)), *block)
                    self.trace[selection] = np.diff(cumulative_t, axis=0, prepend=prev_t[None])
                    self.deriv[selection] = np.diff(cumulative_d, axis=0, prepend=prev_d[None])
                    prev_t, prev_d = cumulative_t[-1], cumulative_d[-1]
