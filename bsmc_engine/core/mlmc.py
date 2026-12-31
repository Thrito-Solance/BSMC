"""Minimal multilevel Monte Carlo estimate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MLMCLevelResult:
    level: int
    N_l: int
    mean_correction: float
    variance: float
    mse_contribution: float


def lagrange_N_l(cost: np.ndarray, variance: np.ndarray, epsilon: float) -> np.ndarray:
    cost = np.asarray(cost, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if cost.ndim != 1 or variance.shape != cost.shape:
        raise ValueError("cost and variance must be matching one-dimensional arrays")
    if np.any(cost <= 0) or np.any(variance < 0) or not np.all(np.isfinite(cost)) or not np.all(np.isfinite(variance)):
        raise ValueError("cost must be positive and variance non-negative")
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be positive and finite")
    N = (2 / (epsilon * epsilon)) * np.sqrt(variance * cost) * np.sum(np.sqrt(variance / cost))
    return np.ceil(N).astype(int)


def coupled_mlmc(
    coupler: Callable[[int, np.random.Generator], tuple[float, float]],
    levels: int,
    N_l: np.ndarray,
    rng: np.random.Generator,
    bias_squared: float | None = None,
) -> tuple[float, list[MLMCLevelResult], float | None]:
    """
    Return estimate, level details, and MSE.

    The MSE is variance-only unless an explicit finite-level bias squared is
    supplied.  In that case callers receive ``None`` instead of a misleading
    numeric total.  Supplying ``bias_squared`` is an opt-in contract and never
    estimates bias silently.
    """
    N_l = np.asarray(N_l, dtype=int)
    if levels <= 0 or len(N_l) != levels:
        raise ValueError("levels and N_l length must agree")
    if np.any(N_l <= 0):
        raise ValueError("N_l entries must be positive")
    level_results = []
    estimate = 0.0
    for level, count in enumerate(N_l):
        differences = np.empty(count, dtype=float)
        for i in range(count):
            fine, coarse = coupler(level, rng)  # exactly one paired call
            differences[i] = fine - coarse
        mean = float(np.mean(differences))
        variance = float(np.var(differences, ddof=1)) if count > 1 else 0.0
        mse_contribution = variance / count
        level_results.append(MLMCLevelResult(level, int(count), mean, variance, mse_contribution))
        estimate += mean
    variance_sum = float(sum(r.variance / r.N_l for r in level_results))
    if bias_squared is None:
        return estimate, level_results, None
    if not np.isfinite(bias_squared) or bias_squared < 0:
        raise ValueError("bias_squared must be finite and non-negative")
    return estimate, level_results, variance_sum + float(bias_squared)


def mlmc_mse_kind(bias_squared: float | None) -> str:
    """Name the MSE contract explicitly for reporting and callers."""
    return "variance_only" if bias_squared is None else "variance_plus_bias_squared"
