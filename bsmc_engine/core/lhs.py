"""Latin hypercube sampling with explicit modes and proposals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LHSSpec:
    dimension: int
    block_size: int = 1
    mode: str = "random"


def lhs(spec: LHSSpec, rng: np.random.Generator) -> np.ndarray:
    if spec.dimension <= 0 or spec.block_size <= 0:
        raise ValueError("dimension and block_size must be positive")
    if spec.mode not in {"random", "centered"}:
        raise ValueError("mode must be 'random' or 'centered'")
    n = spec.block_size
    d = spec.dimension
    design = np.zeros((n, d), dtype=float)
    for j in range(d):
        strata = (np.arange(n) + 0.5) / n if spec.mode == "centered" else (np.arange(n) + rng.random(n)) / n
        if spec.mode == "random":
            rng.shuffle(strata)
        design[:, j] = strata
    return design


def log_proposal(design: np.ndarray) -> float:
    design = np.asarray(design, dtype=float)
    if design.size == 0 or np.any(~np.isfinite(design)):
        return -np.inf
    return 0.0
