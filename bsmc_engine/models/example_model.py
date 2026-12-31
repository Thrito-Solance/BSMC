"""Minimal Gaussian example system model."""

from __future__ import annotations

import numpy as np


class ExampleGaussianModel:
    def __init__(self, noise_variance: float = 1.0):
        if noise_variance <= 0 or not np.isfinite(noise_variance):
            raise ValueError("noise_variance must be positive and finite")
        self.noise_variance = noise_variance

    def log_likelihood(self, parameters: np.ndarray, observations: np.ndarray) -> float:
        parameters = np.asarray(parameters, dtype=float)
        observations = np.asarray(observations, dtype=float)
        if parameters.ndim != 1 or parameters.size != 1:
            raise ValueError("ExampleGaussianModel expects one parameter")
        if not np.all(np.isfinite(parameters)) or not np.all(np.isfinite(observations)):
            raise ValueError("parameters and observations must be finite")
        residual = observations - parameters[0]
        value = -0.5 * np.sum(residual * residual / self.noise_variance + np.log(2 * np.pi * self.noise_variance))
        return float(value)
