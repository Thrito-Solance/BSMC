"""Convergence diagnostics."""

from __future__ import annotations

import numpy as np


def rhat(chains: np.ndarray) -> np.ndarray:
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3:
        raise ValueError("chains must have shape (chains, draws, parameters)")
    c, n, d = chains.shape
    if c < 2 or n < 2:
        raise ValueError("R-hat requires at least two chains and two draws")
    if np.any(~np.isfinite(chains)):
        raise ValueError("chains contain NaN or infinity")
    chain_means = np.mean(chains, axis=1)
    chain_vars = np.var(chains, axis=1, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = n * np.var(chain_means, axis=0, ddof=1)
    var_plus = (n - 1) / n * W + B / n
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.sqrt(var_plus / W)
    return np.asarray(result)


def ess(chains: np.ndarray) -> np.ndarray:
    """Estimate ESS from chain autocovariance.

    For each chain and parameter, autocovariance is normalized by ``n`` and
    summed over every lag using the Geyer-style pair weight
    ``2 * (1 - lag / n)``.  The integrated autocorrelation time is floored at
    one, so ESS is capped at ``c * n`` for constant or effectively
    non-autocorrelated chains.  This is not rank-normalized R-hat or a
    split-chain ESS implementation.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim != 3:
        raise ValueError("chains must have shape (chains, draws, parameters)")
    c, n, d = chains.shape
    if c < 1 or n < 2:
        raise ValueError("ESS requires at least one chain and two draws")
    if np.any(~np.isfinite(chains)):
        raise ValueError("chains contain NaN or infinity")
    autocovariances = np.empty((c, d, n), dtype=float)
    for i in range(c):
        for j in range(d):
            x = chains[i, :, j]
            x = x - np.mean(x)
            if np.dot(x, x) == 0:
                autocovariances[i, j, :] = 0.0
                continue
            covariance = np.correlate(x, x, mode="full")[n - 1:] / n
            autocovariances[i, j, :] = covariance
    mean_var = np.mean(autocovariances[:, :, 0], axis=0)
    mean_var = np.where(mean_var == 0, 1.0, mean_var)
    total = mean_var.copy()
    for lag in range(1, n):
        rho = np.mean(autocovariances[:, :, lag], axis=0) / mean_var
        total += 2 * (1 - lag / n) * rho
    total = np.maximum(total, mean_var)
    return np.asarray(c * n / (total / mean_var))


def ess_per_cost(chains: np.ndarray, cost: float) -> np.ndarray:
    if cost <= 0 or not np.isfinite(cost):
        raise ValueError("cost must be positive and finite")
    return ess(chains) / cost
