"""A deterministic Metropolis-Hastings sampler."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def metropolis_hastings(
    log_target: Callable[[np.ndarray], float],
    initial: np.ndarray,
    draws: int,
    rng: np.random.Generator,
    proposal_scale: float = 0.1,
    jitter_scale: float = 0.0,
) -> np.ndarray:
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1 or initial.size == 0:
        raise ValueError("initial state must be a non-empty vector")
    if draws <= 0:
        raise ValueError("draws must be positive")
    if proposal_scale <= 0 or not np.isfinite(proposal_scale):
        raise ValueError("proposal_scale must be positive and finite")
    if jitter_scale < 0 or not np.isfinite(jitter_scale):
        raise ValueError("jitter_scale must be finite and non-negative")
    current = initial.copy()
    current_logp = float(log_target(current))
    if not np.isfinite(current_logp):
        raise ValueError("initial state has no finite target probability")
    samples = np.empty((draws, initial.size), dtype=float)
    for i in range(draws):
        proposal = current + rng.normal(0.0, proposal_scale, size=current.size)
        if jitter_scale > 0:
            proposal = proposal + rng.normal(0.0, jitter_scale, size=current.size)
        proposal_logp = float(log_target(proposal))
        if np.isnan(proposal_logp):
            raise FloatingPointError("NaN log target encountered")
        if np.isneginf(proposal_logp):
            accepted = False
        else:
            log_alpha = min(0.0, proposal_logp - current_logp)
            accepted = bool(np.log(rng.random()) < log_alpha)
        if accepted:
            current = proposal
            current_logp = proposal_logp
        samples[i] = current
    return samples
