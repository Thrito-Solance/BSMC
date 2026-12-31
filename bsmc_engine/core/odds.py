"""Odds, log-odds, and probability transformations."""

import numpy as np


def probabilities_to_odds(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if np.any(p == 1):
        return np.divide(p, 1 - p, out=np.full(p.shape, np.inf), where=p != 1)
    return p / (1 - p)


def odds_to_probabilities(o: np.ndarray) -> np.ndarray:
    o = np.asarray(o, dtype=float)
    if np.any(~np.isfinite(o)) or np.any(o < 0):
        raise ValueError("odds must be finite and non-negative")
    return o / (1 + o)


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p <= 0) or np.any(p >= 1):
        raise ValueError("log odds require probabilities strictly between 0 and 1")
    return np.log(p) - np.log1p(-p)


def inv_log_odds(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(x)):
        raise ValueError("log odds must be finite")
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))
