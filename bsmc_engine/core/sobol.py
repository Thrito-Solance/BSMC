"""Small centered-Saltelli Sobol analysis."""

from __future__ import annotations

import numpy as np


def centered_saltelli(YA: np.ndarray, YB: np.ndarray, YAB: np.ndarray, YBA: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    YA = np.asarray(YA, dtype=float)
    YB = np.asarray(YB, dtype=float)
    YAB = np.asarray(YAB, dtype=float)
    if YA.ndim != 2 or YB.shape != YA.shape or YAB.shape != YA.shape:
        raise ValueError("YA, YB, and YAB must have matching two-dimensional shapes")
    if YBA is not None:
        YBA = np.asarray(YBA, dtype=float)
        if YBA.shape != YA.shape:
            raise ValueError("YBA must match the other matrices")
    valid = np.isfinite(YA) & np.isfinite(YB) & np.isfinite(YAB)
    if YBA is not None:
        valid &= np.isfinite(YBA)
    S1 = np.empty(YA.shape[1])
    ST = np.empty(YA.shape[1])
    for j in range(YA.shape[1]):
        mask = valid[:, j]
        if np.count_nonzero(mask) < 2:
            S1[j] = np.nan
            ST[j] = np.nan
            continue
        a = YA[mask, j]
        b = YB[mask, j]
        ab = YAB[mask, j]
        variance = np.var(np.concatenate((a, b)), ddof=1)
        if variance == 0:
            S1[j] = 0.0
        else:
            S1[j] = np.mean(b * (ab - a)) / variance
        if YBA is not None:
            ba = YBA[mask, j]
            ST[j] = 1.0 - np.mean(b * (ba - a)) / variance if variance != 0 else 0.0
        else:
            ST[j] = np.nan
    return S1, ST


def bootstrap_sobol_se(YA: np.ndarray, YB: np.ndarray, YAB: np.ndarray, YBA: np.ndarray | None, seed: int, replicates: int = 200) -> tuple[np.ndarray, np.ndarray]:
    if replicates <= 1:
        raise ValueError("replicates must exceed one")
    rng = np.random.default_rng(seed)
    n = YA.shape[0]
    s1_values = []
    st_values = []
    for _ in range(replicates):
        indices = rng.integers(0, n, size=n)
        s1, st = centered_saltelli(YA[indices], YB[indices], YAB[indices], None if YBA is None else YBA[indices])
        s1_values.append(s1)
        st_values.append(st)
    return np.nanstd(np.asarray(s1_values), axis=0, ddof=1), np.nanstd(np.asarray(st_values), axis=0, ddof=1)
