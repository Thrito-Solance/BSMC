"""Forecast calibration diagnostics."""

from __future__ import annotations

import numpy as np


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim == 0:
        raise ValueError("y and p must have matching non-scalar shapes")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(p)):
        raise ValueError("y and p must be finite")
    if np.any(y < 0) or np.any(y > 1) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("y and p must lie in [0, 1]")
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray, clip: float = 1e-12) -> tuple[float, int]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim == 0:
        raise ValueError("y and p must have matching non-scalar shapes")
    if clip <= 0 or clip >= 0.5:
        raise ValueError("clip must be between 0 and 0.5")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(p)):
        raise ValueError("y and p must be finite")
    if np.any(y < 0) or np.any(y > 1) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("y and p must lie in [0, 1]")
    clipped = np.clip(p, clip, 1 - clip)
    dropped = int(np.count_nonzero(clipped != p))
    losses = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
    return float(np.mean(losses)), dropped


def pit_diagnostics(pit: np.ndarray, bins: int = 10) -> dict[str, np.ndarray | float]:
    pit = np.asarray(pit, dtype=float)
    if pit.ndim != 1 or pit.size == 0:
        raise ValueError("PIT values must be a non-empty vector")
    if np.any(~np.isfinite(pit)) or np.any(pit < 0) or np.any(pit > 1):
        raise ValueError("PIT values must lie in [0, 1]")
    if bins < 2:
        raise ValueError("bins must be at least two")
    counts, edges = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    frequencies = counts / pit.size
    uniform = np.ones(bins) / bins
    return {"counts": counts, "edges": edges, "frequency": frequencies, "deviation": float(np.max(np.abs(frequencies - uniform)))}
