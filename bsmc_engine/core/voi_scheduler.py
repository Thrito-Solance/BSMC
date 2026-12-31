"""Budgeted, abstention-aware ranking for Sobol/MLMC escalation."""

from __future__ import annotations

import numpy as np


def rank_escalation(
    st: np.ndarray,
    cost_weight: float,
    stochastic_warning: bool = False,
    crossover_proximity: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Return deterministic parameter/cell indices and whether ranking is certified."""
    st = np.asarray(st, dtype=float)
    if st.ndim != 1 or st.size == 0:
        raise ValueError("ST must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(st)) or np.any(st < 0):
        return np.arange(st.size), False
    if not np.isfinite(cost_weight) or cost_weight <= 0:
        return np.arange(st.size), False
    if stochastic_warning:
        if crossover_proximity is None:
            return np.arange(st.size), False
        proximity = np.asarray(crossover_proximity, dtype=float)
        if proximity.shape != st.shape or not np.all(np.isfinite(proximity)):
            return np.arange(st.size), False
        return np.asarray(
            sorted(range(st.size), key=lambda i: (proximity[i], i)),
            dtype=int,
        ), False

    base = st / cost_weight
    return np.asarray(
        sorted(range(st.size), key=lambda i: (-base[i], i)),
        dtype=int,
    ), True
