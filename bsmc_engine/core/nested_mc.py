"""Basic nested Monte Carlo estimator."""

from __future__ import annotations

import numpy as np


def nested_mc(inner: callable, outer_samples: int, inner_samples: int, outer_rng: np.random.Generator, inner_rng: np.random.Generator) -> float:
    if outer_samples <= 0 or inner_samples <= 0:
        raise ValueError("sample counts must be positive")
    estimates = []
    for _ in range(outer_samples):
        inner_values = [float(inner(outer_rng, inner_rng)) for _ in range(inner_samples)]
        estimates.append(float(np.mean(inner_values)))
    return float(np.mean(estimates))
