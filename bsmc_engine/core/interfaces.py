"""Core interfaces and result containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    mean: float
    variance: float
    samples: np.ndarray | None = None


class BaseSystemModel(Protocol):
    """A model contract.  log_likelihood must not request or mutate RNG state."""

    def log_likelihood(self, parameters: np.ndarray, observations: np.ndarray) -> float:
        ...


@runtime_checkable
class CoupledSimulatorProtocol(Protocol):
    def coupled_call(self, parameters: np.ndarray, level: int, rng_key: np.random.Generator) -> tuple[float, float]:
        """Return exactly one paired fine/coarse estimate."""

        ...


class HierarchicalModelMixin:
    def log_joint(self, parameters: np.ndarray, observations: np.ndarray) -> float:
        raise NotImplementedError


class SimplexPriorProvider(Protocol):
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        ...
