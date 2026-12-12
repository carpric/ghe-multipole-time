"""Time-panel coupling of grout multipoles, pipe conditions and exterior heat flux."""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .circuit import LinearCircuit
from .ground import Ground
from .layers import self_panels


@dataclass
class Result:
    time: np.ndarray
    pipe_wall: np.ndarray
    fluid: np.ndarray
    pipe_heat: np.ndarray
    wall_modes: np.ndarray
    probes: np.ndarray
    snapshots: dict
    densities: np.ndarray | None = None


def _history(kernel, densities, step):
    if step == 0:
        return np.zeros(kernel.shape[1])
    return np.einsum("lij,lj->i", kernel[1:step+1], densities[:step][::-1], optimize=False)


def run(layers, conductivity, beta, control, *, circuit=None, circuit_drop=None, velocities=None,
        ground=None, probe_points=(), snapshot_steps=(), retain_densities=False):
    """Solve dimensionless heat transfer. Panel inputs apply on (t[n-1], t[n]].

    With circuit_drop set, control is total line power of a two-leg U circuit.
    A LinearCircuit takes one driving history per circuit row. With neither
    argument, control[n,j] prescribes each representative fluid temperature.
    A Ground instance enables vector Péclet histories and exterior field sampling.
    Omitting it uses a heat layer on the unbounded, purely conductive exterior.
    """
    dt, steps = layers.dt, layers.count
    w = layers.width
    npipes = len(layers.pipes)
    beta = np.asarray(beta, dtype=float)
    if npipes < 1 or beta.shape != (npipes,) or np.min(beta) <= 0 or conductivity <= 0:
        raise ValueError("Every pipe requires a positive Robin length and conductivity.")
    rates = 2*np.pi * conductivity * np.array([p.radius for p in layers.pipes]) / beta
    control = np.asarray(control, dtype=float)
    if circuit_drop is not None:
        if circuit is not None or npipes != 2 or control.shape != (steps,):
            raise ValueError("The single-U shortcut requires two pipes and one power history.")
        circuit = LinearCircuit(np.array([[0., 0.], [1., -1.]]),
                                np.array([[1., 1.], [-circuit_drop, -circuit_drop]]))
        control = np.column_stack((control, np.zeros(steps)))
    if control.shape != (steps, npipes):
        raise ValueError("Supply one temperature or circuit equation per pipe and time panel.")
    if circuit is None:
        feedback, driving = np.zeros((npipes, npipes)), control
    else:
        feedback, driving = circuit.eliminate(rates, control)
    vel = np.zeros((steps, 2)) if velocities is None else np.asarray(velocities, dtype=float)
    if vel.shape != (steps, 2):
        raise ValueError("Supply one two-component Péclet vector per time panel.")
    if ground is None and (np.any(vel) or len(probe_points) or len(snapshot_steps)):
        raise ValueError("Exterior field output and nonzero flow require a radial ground.")
    if ground is not None and (ground.width < w or ground.dt != dt):
        raise ValueError("The two media must use the same angular order and time grid.")
    psize = npipes * w
    size = psize + w
    pipes = slice(0, psize)
    wall = slice(psize, size)
    uniform = np.zeros((psize, npipes))
    uniform[::w] = np.eye(npipes)
    wall_feedback = uniform @ feedback @ uniform.T
    robin = np.repeat(beta, w)
    def pipe_operator(temp, derivative):
        return temp[pipes] - wall_feedback @ temp[pipes] - robin[:, None] * derivative[pipes]
    trace, deriv = layers.trace, layers.deriv
    pipe_lhs = pipe_operator(trace[0], deriv[0])
    factors = OrderedDict()
    densities = np.empty((steps, size))
    from .spectral import SpectralWall
    separated = isinstance(ground, SpectralWall)
    if separated and (not np.allclose(vel,[ground.pe,0.]) or len(probe_points)):
        raise ValueError("The separated wall requires constant x flow. Use snapshots for spatial output.")
    if separated:
        state = ground.initial()
        lhs_wall = conductivity*deriv[0,wall]+ground.matrix@trace[0,wall]
        wall_lu = lu_factor(np.vstack((pipe_lhs,lhs_wall)))
    elif ground is None:
        gt, gd = self_panels(1., 1., layers.order, dt, steps, False)
        exterior = np.empty((steps, w))
        mat = np.block([[pipe_lhs, np.zeros((psize, w))],
                        [trace[0, wall], -np.diag(gt[0])],
                        [conductivity*deriv[0, wall], -np.diag(gd[0])]])
        circle_lu = lu_factor(mat)
    else:
        state = np.zeros(ground.mass_step.shape[0])
    pipe_wall = np.zeros((steps, npipes))
    wall_modes = np.zeros((steps, w))
    samples = np.zeros((steps, len(probe_points)))
    snapshots = {}
    requested = set(snapshot_steps)
    points = np.asarray(probe_points)
    for k in range(steps):
        past_t = _history(trace, densities, k)
        past_d = _history(deriv, densities, k)
        rhs_p = (uniform @ driving[k] - past_t[pipes] + wall_feedback @ past_t[pipes]
                 + robin * past_d[pipes])
        if separated:
            rhs_w=-conductivity*past_d[wall]-ground.matrix@past_t[wall]-ground.history_flux(state)
            densities[k]=lu_solve(wall_lu,np.r_[rhs_p,rhs_w])
        elif ground is None:
            old_gt = np.sum(gt[1:k+1] * exterior[:k][::-1], axis=0)
            old_gd = np.sum(gd[1:k+1] * exterior[:k][::-1], axis=0)
            rhs = np.r_[rhs_p, old_gt - past_t[wall], old_gd - conductivity * past_d[wall]]
            solved = lu_solve(circle_lu, rhs)
            densities[k], exterior[k] = solved[:size], solved[size:]
        else:
            key = tuple(vel[k])
            ilu, coupling, edge, schur = ground.factor(key)
            if key not in factors:
                lhs_wall = conductivity * deriv[0, wall] + schur[:w,:w] @ trace[0, wall]
                factors[key] = lu_factor(np.vstack((pipe_lhs, lhs_wall)))
                if len(factors) > 8:
                    factors.popitem(last=False)
            factors.move_to_end(key)
            exterior_width = ground.width
            previous = ground.mass_step @ state
            pred = ilu.solve(previous[exterior_width:])
            free_flux = edge[:w] @ pred - previous[:w]
            rhs_w = -conductivity * past_d[wall] - schur[:w,:w] @ past_t[wall] - free_flux
            densities[k] = lu_solve(factors[key], np.r_[rhs_p, rhs_w])
        temp = past_t + trace[0] @ densities[k]
        pipe_wall[k] = temp[:psize:w]
        wall_modes[k] = temp[wall]
        if separated:
            state=ground.advance(state,temp[wall])
            if k+1 in requested:
                snapshots[k+1] = tuple(part.copy() for part in state)
        elif ground is not None:
            state[:w] = temp[wall]
            state[exterior_width:] = pred - coupling[:,:w] @ temp[wall]
            if points.size:
                samples[k] = ground.evaluate(state, points[:, 0], points[:, 1])
            if k+1 in requested:
                snapshots[k+1] = state.copy()
    fluid = driving + pipe_wall @ feedback.T
    return Result(np.arange(1, steps+1)*dt, pipe_wall, fluid,
                  (fluid-pipe_wall)*rates, wall_modes, samples, snapshots,
                  densities if retain_densities else None)
