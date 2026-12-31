"""Small bounded paraconsistent signal helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TruthVal:
    t: float
    f: float

    def __post_init__(self):
        if not np.isfinite(self.t) or not np.isfinite(self.f) or self.t < 0 or self.f < 0:
            raise ValueError("truth values must be finite and non-negative")


class GlutHistoryBuffer:
    def __init__(self, capacity: int = 256, penalty: float = 1.0):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if penalty < 0 or not np.isfinite(penalty):
            raise ValueError("penalty must be finite and non-negative")
        self.capacity = capacity
        self.penalty = penalty
        self._values: list[TruthVal] = []

    def add(self, value: TruthVal) -> None:
        self._values.append(value)
        if len(self._values) > self.capacity:
            del self._values[: len(self._values) - self.capacity]

    def __len__(self) -> int:
        return len(self._values)


def expit(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    positive = x >= 0
    output = np.empty_like(x)
    output[positive] = 1 / (1 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    output[~positive] = exp_x / (1 + exp_x)
    return output.item() if output.ndim == 0 else output


def classify_clash(value: TruthVal, threshold: float = 0.5) -> bool:
    if threshold < 0 or threshold > 1:
        raise ValueError("threshold must be in [0, 1]")
    glut = np.clip(value.t + value.f - 1, 0.0, 1.0)
    return bool(expit(glut - threshold) >= 0.5)


def bounded_penalty(history: GlutHistoryBuffer) -> float:
    if len(history) == 0:
        return 0.0
    mean_glut = np.mean([
        np.clip(v.t + v.f - 1, 0.0, 1.0) for v in history._values
    ])
    return float(np.clip(history.penalty * mean_glut, 0.0, history.penalty))
