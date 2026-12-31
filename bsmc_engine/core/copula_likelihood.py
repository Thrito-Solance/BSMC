"""Feature-flagged copula likelihood adapters."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_gaussian_copula(u: np.ndarray, correlation: np.ndarray) -> float:
    u = np.asarray(u, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    if u.ndim != 2 or u.shape[1] != correlation.shape[0] or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("u and correlation shapes are incompatible")
    if np.any(~np.isfinite(u)) or np.any(u <= 0) or np.any(u >= 1):
        raise ValueError("copula uniforms must be strictly between 0 and 1")
    from scipy.special import ndtri
    z = ndtri(u)
    sign, logdet = np.linalg.slogdet(correlation)
    if sign <= 0:
        raise ValueError("correlation matrix must be positive definite")
    inv = np.linalg.inv(correlation)
    quad = np.sum(z @ inv * z, axis=1)
    return float(-0.5 * (u.shape[1] * np.log(2 * np.pi) + logdet + np.mean(quad) - np.mean(np.sum(z * z, axis=1))))


def clayton_log_density(u: np.ndarray, theta: float) -> float:
    u = np.asarray(u, dtype=float)
    d = u.shape[-1] if u.ndim >= 1 else 0
    if d < 2:
        raise ValueError("Clayton density requires at least two dimensions")
    if np.any(~np.isfinite(u)) or np.any(u <= 0) or np.any(u >= 1):
        raise ValueError("Clayton uniforms must be strictly between 0 and 1")
    if not np.isfinite(theta) or theta < 0:
        raise ValueError("theta must be finite and non-negative")
    if theta == 0:
        return 0.0
    if d > 64 and theta >= 1e4:
        raise FloatingPointError("Clayton high-dimensional density overflow guard")
    t = np.asarray(u, dtype=float)
    powers = -theta * np.log(t)
    log_sum = logsumexp(powers, axis=-1)
    ratio = (d - 1) * np.exp(-log_sum)
    if np.any(ratio >= 1):
        raise FloatingPointError("Clayton log-density overflowed")
    log_base = log_sum + np.log1p(-ratio)
    result = (-(theta + 1)) * np.sum(np.log(t), axis=-1) + (-d - 1 / theta) * log_base
    result = np.asarray(result)
    if np.any(~np.isfinite(result)):
        raise FloatingPointError("Clayton log-density overflowed")
    return float(np.mean(result))


def blended_log_likelihood(u: np.ndarray, correlation: np.ndarray, theta: float, weight: float) -> float:
    if weight < 0 or weight > 1:
        raise ValueError("blend weight must be in [0, 1]")
    gaussian = log_gaussian_copula(u, correlation)
    clayton = clayton_log_density(u, theta)
    return (1 - weight) * gaussian + weight * clayton


def mh_jitter_guard(
    value: float,
    proposal: float,
    rng: np.random.Generator,
    jitter_scale: float = 0.0,
) -> bool:
    if jitter_scale < 0 or not np.isfinite(jitter_scale):
        raise ValueError("jitter_scale must be finite and non-negative")
    if not np.isfinite(value) or not np.isfinite(proposal):
        raise ValueError("MH values must be finite")
    log_alpha = min(0.0, proposal - value)
    return bool(np.log(rng.random()) < log_alpha)
