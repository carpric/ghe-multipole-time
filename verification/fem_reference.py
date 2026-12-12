"""Independent full-domain P1 solver on fitted triangles with Crank--Nicolson time steps.

The FE and multipole calculations share the physical inputs and observation times.
The exterior velocity is constructed from a continuous piecewise-linear streamfunction.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay


def ring(x, y, r, n):
    angles = np.arange(n) * (2*np.pi / n)
    return np.column_stack((x + r*np.cos(angles), y + r*np.sin(angles)))


def fitted_mesh(pipes, spacing, nwall, nr, outer):
    wall = ring(0, 0, 1, nwall)
    pieces = [wall]
    edges = []
    start = nwall
    for x, y, r in pipes:
        n = max(24, 4*round(2*np.pi*r / (4*spacing)))
        pieces.append(ring(x, y, r, n))
        ids = np.arange(start, start+n)
        edges.append(np.column_stack((ids, np.roll(ids, -1))))
        start += n
    # A triangular lattice supplies interior points; the fitted rings supply the traces.
    pts = []
    for j, y in enumerate(np.arange(-1, 1 + spacing, np.sqrt(3)*spacing / 2)):
        xx = np.arange(-1, 1 + spacing, spacing) + (j % 2)*spacing / 2
        mask = np.hypot(xx, y) < 1 - .65*spacing
        for x0, y0, r in pipes:
            mask &= np.hypot(xx - x0, y - y0) > r + .65*spacing
        pts.extend((x, y) for x in xx[mask])
    pieces.append(np.asarray(pts))
    pg = np.vstack(pieces)
    tris = Delaunay(pg).simplices.copy()
    centres = pg[tris].mean(axis=1)
    keep = np.ones(len(tris), dtype=bool)
    for x, y, r in pipes:
        keep &= np.hypot(centres[:, 0]-x, centres[:, 1]-y) > r
    tg = tris[keep]
    # Check all physical edges of the perforated triangulation.
    sides = np.vstack([tg[:, [0, 1]], tg[:, [1, 2]], tg[:, [2, 0]]])
    names, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    got = {tuple(v) for v in names[counts == 1]}
    ids = np.arange(nwall)
    expected = np.vstack([np.column_stack((ids, np.roll(ids, -1))), *edges])
    if got != {tuple(v) for v in np.sort(expected, axis=1)}:
        raise RuntimeError("The mesh does not conform to every circular boundary polygon.")
    allp = [pg]
    allt = [tg]
    inner = ids
    start = len(pg)
    for k, r in enumerate(np.geomspace(1., outer, nr+1)[1:]):
        allp.append(r * wall)
        outer_ids = np.arange(start, start+nwall)
        i, j = inner, np.roll(inner, -1)
        a, b = outer_ids, np.roll(outer_ids, -1)
        # Alternate diagonals to avoid a preferred angular sense.
        pick = (ids + k) % 2 == 0
        for mask, first, second in ((pick, [i, a, b], [i, b, j]),
                                    (~pick, [i, a, j], [j, a, b])):
            allt.extend((np.column_stack(first)[mask], np.column_stack(second)[mask]))
        inner = outer_ids
        start += nwall
    return np.vstack(allp), np.vstack(allt), len(tg), edges, inner


class FiniteElements:
    def __init__(self, pipes, conductivity, diffusivity, beta, circuit_drop, *,
                 spacing=.034, nwall=128, nr=128, outer=40.):
        xy, tri, ng, boundaries, far_ids = fitted_mesh(pipes, spacing, nwall, nr, outer)
        self.nodes, self.triangles = len(xy), len(tri)
        self.coordinates, self.connectivity = xy, tri
        self.ground_triangles = tri[ng:]
        self.ground_vertices = xy[tri[ng:]]
        self.free = int(far_ids[0])
        pp = xy[tri]
        x, y = pp[:, :, 0], pp[:, :, 1]
        x1, x2 = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]
        y1, y2 = y[:, 1]-y[:, 0], y[:, 2]-y[:, 0]
        det = x1*y2 - x2*y1
        area = np.abs(det) / 2
        grad = np.stack((np.column_stack((y[:, 1]-y[:, 2], y2, -y1)),
                         np.column_stack((x[:, 2]-x[:, 1], -x2, x1))), axis=2) / det[:, None, None]
        rows = np.repeat(tri, 3, axis=1).ravel()
        cols = np.tile(tri, (1, 3)).ravel()
        def assemble(local):
            return sparse.coo_matrix((local.ravel(), (rows, cols)),
                                     shape=(len(xy), len(xy))).tocsr()
        lam = np.where(np.arange(len(tri)) < ng, conductivity, 1.)
        capacity = np.where(np.arange(len(tri)) < ng, conductivity/diffusivity, 1.)
        mass = assemble((area*capacity/12)[:, None, None] * (1 + np.eye(3)))
        self.heat_weights = np.asarray(mass.sum(axis=0)).ravel()[:self.free]
        probe_edges = []
        probe_weights = []
        for xprobe in (2., -2., 4., -4.):
            # Both probe radii lie on fitted mesh edges along y=0.
            s = np.sign(xprobe)
            ids = np.flatnonzero((s*xy[:, 0] >= 1-1.e-12) & (np.abs(xy[:, 1]) < 1.e-11))
            ids = ids[np.argsort(s*xy[ids, 0])]
            j = np.searchsorted(s*xy[ids, 0], abs(xprobe))
            if j == 0 or j == len(ids):
                raise ValueError("The numerical reference needs its four probes inside the annulus.")
            a,b = ids[j-1:j+1]
            frac = (xprobe - xy[a,0])/(xy[b,0] - xy[a,0])
            probe_edges.append((a,b))
            probe_weights.append((1-frac,frac))
        self.probe_edges = np.asarray(probe_edges)
        self.probe_weights = np.asarray(probe_weights)
        stiff = assemble((area*lam)[:, None, None] * np.einsum("eia,eja->eij", grad, grad))
        self.wall_weights = np.zeros(self.free)
        self.wall_weights[:nwall] = 1/nwall
        self.mass = mass[:self.free, :self.free]
        self.advection = []
        rr = np.sum(xy**2, axis=1)
        potential = 1 - 1/np.maximum(rr, 1.)
        potential[:nwall] = 0.
        for stream in (xy[:, 1]*potential, -xy[:, 0]*potential):
            dp = np.einsum("ei,eia->ea", stream[tri], grad)
            velocity = np.column_stack((dp[:, 1], -dp[:, 0]))
            velocity[:ng] = 0
            directional = np.einsum("ea,eja->ej", velocity, grad)
            mat = assemble((area/3)[:, None, None]*np.repeat(directional[:, None, :], 3, axis=1))
            self.advection.append(mat[:self.free, :self.free])
        flux_cols = []
        for es, lengthscale in zip(boundaries, beta):
            length = np.linalg.norm(xy[es[:, 1]] - xy[es[:, 0]], axis=1)
            h = conductivity / lengthscale
            boundary_mass = h*(length/6)[:, None, None] * np.array([[2., 1.], [1., 2.]])
            stiff += sparse.coo_matrix((boundary_mass.ravel(),
                       (np.repeat(es, 2, axis=1).ravel(), np.tile(es, (1, 2)).ravel())),
                       shape=stiff.shape).tocsr()
            flux_cols.append(np.bincount(es.ravel(), weights=np.repeat(h*length/2, 2),
                                         minlength=len(xy))[:self.free])
        columns = np.column_stack(flux_cols)
        htotal = columns.sum(axis=0)
        self.pipe_means = (columns / htotal).T
        total = sparse.csr_matrix(columns.sum(axis=1)[:, None])
        self.weights = htotal / sum(htotal)
        self.conductances = htotal
        self.port_columns = columns
        self.prescribed_stiffness = stiff[:self.free, :self.free].tocsr()
        self.base = self.prescribed_stiffness - (total @ total.T) / sum(htotal)
        if circuit_drop is not None:
            if len(htotal) != 2:
                raise ValueError("The single-U shortcut requires exactly two pipes.")
            self.offsets = (1 + circuit_drop*np.array([htotal[1], -htotal[0]])) / sum(htotal)
            self.force = columns @ self.offsets
        self._cache = {}

    def run(self, dt, power, velocity):
        n = len(power)
        state = np.zeros(self.free)
        out = np.zeros((n, 9))
        for i, (q, vel) in enumerate(zip(power, velocity)):
            key = (dt, *vel)
            if key not in self._cache:
                k = self.base + vel[0]*self.advection[0] + vel[1]*self.advection[1]
                lhs = self.mass / dt + .5 * k
                rhs = self.mass / dt - .5 * k
                self._cache[key] = (splu(lhs.tocsc()), rhs.tocsr())
            lu, rhs = self._cache[key]
            state = lu.solve(rhs @ state + q*self.force)
            mean = self.weights @ (self.pipe_means @ state)
            f1, f2 = mean + self.offsets*q
            probes = np.sum(self.probe_weights * state[self.probe_edges], axis=1)
            out[i] = (mean, f1, f2, self.wall_weights @ state, self.heat_weights @ state, *probes)
        return out
