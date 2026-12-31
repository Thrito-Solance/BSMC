"""Domain-separated, reproducible NumPy random streams."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamSpawn:
    root_seed: int

    def spawn(self, domain: str, index: int = 0) -> np.random.Generator:
        if not isinstance(domain, str) or not domain:
            raise ValueError("domain must be a non-empty string")
        if index < 0:
            raise ValueError("index must be non-negative")
        label = f"bsmc-v1:{domain}:{index}".encode("utf-8")
        digest = hashlib.sha256(label).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**64)
        mixed = (self.root_seed & ((1 << 64) - 1)) ^ seed
        return np.random.default_rng(np.random.SeedSequence(mixed))

    def spawn_many(self, domain: str, count: int) -> list[np.random.Generator]:
        if count < 0:
            raise ValueError("count must be non-negative")
        return [self.spawn(domain, i) for i in range(count)]
