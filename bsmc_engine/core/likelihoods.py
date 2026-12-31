"""Common Gaussian and binomial likelihood helpers."""

from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr


def gaussian_log_likelihood(observations: np.ndarray, mean: float, variance: float) -> float:
    observations = np.asarray(observations, dtype=float)
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("variance must be positive and finite")
    if not np.all(np.isfinite(observations)):
        raise ValueError("observations must be finite")
    residual = observations - mean
    value = -0.5 * np.sum(residual * residual / variance + np.log(2 * np.pi * variance))
    return float(value)


def gaussian_cdf(observations: np.ndarray, mean: float, variance: float) -> np.ndarray:
    observations = np.asarray(observations, dtype=float)
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("variance must be positive and finite")
    return np.asarray(np.exp(log_ndtr((observations - mean) / np.sqrt(variance))))
