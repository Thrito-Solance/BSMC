"""Simple, explicitly projected probability distributions."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def simplex_project(x: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("simplex vector must be non-empty and one-dimensional")
    if not np.all(np.isfinite(x)):
        raise ValueError("simplex coordinates must be finite")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - 1
    indices = np.arange(1, x.size + 1)
    positive = u - cssv / indices > 0
    if not np.any(positive):
        raise ValueError("could not project onto simplex")
    rho = np.nonzero(positive)[0][-1]
    theta = cssv[rho] / (rho + 1)
    projected = np.maximum(x - theta, 0.0)

    # Preserve strict interior coordinates for log-space consumers.
    projected = np.maximum(projected, epsilon)
    projected /= projected.sum()
    return projected


class DirichletPrior:
    def __init__(self, concentration: np.ndarray):
        concentration = np.asarray(concentration, dtype=float)
        if concentration.ndim != 1 or concentration.size == 0:
            raise ValueError("concentration must be a non-empty vector")
        if not np.all(np.isfinite(concentration)) or np.any(concentration <= 0):
            raise ValueError("concentration entries must be positive and finite")
        self.concentration = concentration

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if size < 0:
            raise ValueError("size must be non-negative")
        samples = rng.dirichlet(self.concentration, size=size)
        return np.asarray([simplex_project(row) for row in samples])

    def log_probability(self, x: np.ndarray) -> float:
        x = simplex_project(x)
        return float(
            np.sum((self.concentration - 1) * np.log(x))
            - np.sum(gammaln(self.concentration))
            + gammaln(np.sum(self.concentration))
        )
