"""Evaluate the time-domain grout single layers at solid points."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import exp1

from .layers import Circle, basis


def grout_temperatures(layers, diffusivity, histories, x, y, *, radial_points=193, angles=128):
    """One field per density history, at its last panel; all share a geometry and time grid.

    Time integration of the heat kernel is exact on each constant-density panel.
    The logarithmic part of its circular Fourier coefficient is integrated analytically.
    Smooth one-sided radial amplitudes are interpolated before angular synthesis.
    """
    histories = np.asarray(histories)
    cases, steps, size = histories.shape
    width = layers.width
    circles = (*layers.pipes, Circle(0., 0., 1.))
    if size != len(circles)*width or not 1 <= steps <= layers.count or angles <= 2*layers.order:
        raise ValueError("Inconsistent density histories or insufficient angular resolution.")
    if radial_points < 4:
        raise ValueError("Cubic interpolation requires at least four radial samples.")
    x, y = np.broadcast_arrays(x, y)
    out = np.zeros((cases, x.size))
    modes = np.repeat(np.arange(layers.order+1), 2)[1:]
    density_jumps = np.diff(histories, axis=1, prepend=np.zeros_like(histories[:, :1]))[:, ::-1]
    sin2 = np.sin(np.arange(angles)*np.pi/angles)**2
    for index, circle in enumerate(circles):
        a = circle.radius
        dx, dy = x.ravel()-circle.x, y.ravel()-circle.y
        distance = np.hypot(dx, dy)
        if index == len(circles)-1:
            lo, hi = 0., 1.
        else:
            lo, hi = a, 1.+np.hypot(circle.x, circle.y)
        if np.any(distance < lo-1e-10) or np.any(distance > hi+1e-10):
            raise ValueError("Evaluation point lies outside the grout.")
        r = np.linspace(lo, hi, radial_points)
        dist2 = (r[:, None]-a)**2 + 4*r[:, None]*a*sin2
        # At coincidence the combined regular term has the finite limit log(4*d*t)-EulerGamma.
        safe_dist2 = np.maximum(dist2, np.finfo(float).tiny)
        log_d2 = np.log(safe_dist2)
        large, small = np.maximum(a, r), np.minimum(a, r)
        order = np.arange(1, layers.order+1)
        singular = np.column_stack((-2*np.log(large), (small/large)[:, None]**order/order))
        amplitudes = np.zeros((cases, len(r), width))
        block = slice(index*width, (index+1)*width)
        for start in range(0, steps, 12):
            stop = min(start+12, steps)
            lag = np.arange(start+1, stop+1)*layers.dt
            smooth = exp1(safe_dist2[None]/(4*diffusivity*lag[:, None, None])) + log_d2
            modes_smooth = np.fft.rfft(smooth, axis=-1).real[:, :, :layers.order+1]/angles
            cumulative = (a/(2*diffusivity))*(modes_smooth+singular)
            amplitudes += np.einsum("trm,ctm->crm", cumulative[:, :, modes],
                                    density_jumps[:, start:stop, block])
        values = CubicSpline(r, amplitudes, axis=1)(np.clip(distance, lo, hi))
        out += np.einsum("cpm,pm->cp", values, basis(np.arctan2(dy, dx), layers.order))
    return out.reshape((cases, *x.shape))
