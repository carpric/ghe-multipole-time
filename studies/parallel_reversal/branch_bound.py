"""Check the pipe boundary form after eliminating the manifold temperatures."""

import numpy as np
from common import frac, lam, pipes, chi, beta
from tdmultipole.circuit import LinearCircuit


def form(g, f, chi):
    """Exact coefficients for errors in the pipe means, with equal total load."""
    n = len(f)
    s = np.arange(n)
    r = s + n
    t = chi / f
    G = g[s] + g[r]
    capacity = G / (1 + t * g[r])
    I = np.eye(2 * n)
    weighted = (g[s, None] * I[s] + g[r, None] * I[r]) / G[:, None]
    supply = (capacity @ weighted) / capacity.sum()
    branch = capacity[:, None] * (supply - weighted)
    dF = np.vstack((np.tile(supply, (n, 1)), supply - t[:, None] * branch))
    # Verify the elimination independently against the linear circuit in the solver.
    circuit = LinearCircuit.parallel(np.stack([s, r], axis=1), f, chi)
    model, _ = circuit.eliminate(g, I[:1])
    np.testing.assert_allclose(model, dF, atol=5e-13)
    dQ = g[:, None] * (dF - I)
    np.testing.assert_allclose(dQ[s] + dQ[r], branch, atol=5e-13)
    H = -dQ
    residual = dQ.T @ (dQ / g[:, None])
    circuit_term = dQ[r].T @ (t[:, None] * branch)
    bound = residual - dQ[s].T @ (t[:, None] * dQ[s]) / 4
    sym = lambda a: 0.5 * (a + a.T)
    np.testing.assert_allclose(sym(H), sym(residual + circuit_term), atol=5e-12)
    assert np.linalg.eigvalsh(sym(H - bound)).min() > -5e-12
    assert max(t * g[s]) <= 4 and np.linalg.eigvalsh(sym(H)).min() > -5e-12
    return t * g[s], np.linalg.eigvalsh(sym(H))


if __name__ == "__main__":
    g = 2 * np.pi * lam * np.asarray(pipes)[:, 2] / beta
    print("Parallel example", form(g, frac, chi))
    rng = np.random.default_rng(78)
    for n in (2, 3, 4, 5, 8):
        for j in range(50):
            f = rng.dirichlet(np.full(n, 3.0))
            g = np.exp(rng.uniform(-2, 2, 2 * n))
            form(g, f, (4 if j == 0 else rng.uniform(0.01, 4.0)) * min(f / g[:n]))
    print("Checked 250 additional manifold matrices")
