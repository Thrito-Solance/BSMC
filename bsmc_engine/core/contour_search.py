"""Typed contour and saddle search helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContourError(Exception):
    code: str
    message: str

    def __post_init__(self) -> None:
        Exception.__init__(self, f"{self.code}: {self.message}")


def validate_axes(x: np.ndarray, y: np.ndarray) -> None:
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1:
        raise ContourError("shape", "axes must be one-dimensional")
    if x.size < 2 or y.size < 2:
        raise ContourError("size", "axes require at least two points")
    if not np.all(np.isfinite(x.astype(float))) or not np.all(np.isfinite(y.astype(float))):
        raise ContourError("nonfinite", "axes contain NaN or infinity")
    if not np.all(np.diff(x) > 0) or not np.all(np.diff(y) > 0):
        raise ContourError("ordering", "axes must be strictly increasing")


def resolve_saddle_case5(center: np.ndarray, step5: np.ndarray, step10: np.ndarray) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    step5 = np.asarray(step5, dtype=float)
    step10 = np.asarray(step10, dtype=float)
    if center.shape != (2,) or step5.shape != (2,) or step10.shape != (2,) or not np.all(np.isfinite([*center, *step5, *step10])):
        raise ContourError("shape", "saddle inputs must be finite 2-vectors")
    # Tie convention: use the 5-point candidate only when it equals the
    # 10-point candidate coordinate-wise within a 1e-12 absolute/relative
    # tolerance.  Otherwise return the supplied center.  No contour values
    # are linearly interpolated or imputed.
    candidate = center + step5
    far = center + step10
    if np.isclose(candidate, far, rtol=1e-12, atol=1e-12).all():
        return candidate
    return center


resolve_saddle_case_5_10 = resolve_saddle_case5
