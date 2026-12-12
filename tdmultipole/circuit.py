"""Algebraic pipe connections acting on integrated heat rates and uniform fluid temperatures."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearCircuit:
    """The rows prescribe A @ F + D @ Q = u for N independently resolved pipes."""
    temperatures: np.ndarray
    heat_rates: np.ndarray

    def eliminate(self, conductances, inputs):
        h = np.asarray(conductances)
        a, d = (np.asarray(x, dtype=float) for x in (self.temperatures, self.heat_rates))
        if a.shape != (len(h), len(h)) or d.shape != a.shape or inputs.shape[1:] != (len(h),):
            raise ValueError("Supply N circuit equations and one right-hand side per row and panel.")
        dh = d * h
        lhs = a + dh
        if np.linalg.matrix_rank(lhs) != len(h):
            raise ValueError("The circuit does not determine all fluid temperatures.")
        return np.linalg.solve(lhs, dh), np.linalg.solve(lhs, inputs.T).T

    @classmethod
    def parallel(cls, pairs, fractions, chi):
        """Rows: total heat, equal supplies, then per-branch fluid energy balances."""
        pairs = np.asarray(pairs)
        fractions = np.asarray(fractions, dtype=float)
        branches = len(pairs)
        n = 2 * branches
        if (branches < 1 or pairs.shape != (branches, 2)
                or not np.issubdtype(pairs.dtype, np.integer)
                or sorted(pairs.ravel()) != list(range(n))):
            raise ValueError("Each pipe must belong to exactly one supply/return pair.")
        if (fractions.shape != (branches,) or np.any(fractions <= 0)
                or not np.isclose(fractions.sum(), 1.) or not chi > 0):
            raise ValueError("Capacity fractions must be positive and sum to one, with positive chi.")
        a, d = np.zeros((n, n)), np.zeros((n, n))
        d[0] = 1.
        for b, ((supply, ret), fraction) in enumerate(zip(pairs, fractions)):
            if b:
                a[b, supply], a[b, pairs[0, 0]] = 1., -1.
            row = branches + b
            a[row, supply], a[row, ret] = 1., -1.
            d[row, [supply, ret]] = -chi / fraction
        return cls(a, d)
