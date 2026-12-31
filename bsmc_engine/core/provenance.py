"""Deterministic, hash-based provenance manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping


def canonical_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def config_digest(config: Mapping[str, object] | str | Path) -> str:
    if isinstance(config, (str, Path)):
        path = Path(config)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return canonical_digest(dict(config))


def build_run_manifest(
    *,
    config: Mapping[str, object] | str | Path,
    seed_root: int,
    seed_namespace: str,
    mse_kind: str,
    n_clipped: int = 0,
    invalid_fraction: float = 0.0,
    stochastic_warning: bool = False,
    approx_flags: Mapping[str, bool] | None = None,
    goodhart_caveats: tuple[str, ...] = (),
) -> dict[str, object]:
    if seed_root < 0:
        raise ValueError("seed_root must be non-negative")
    if mse_kind not in {"variance_only", "variance_plus_bias_squared"}:
        raise ValueError("unrecognized mse_kind")
    if n_clipped < 0:
        raise ValueError("n_clipped must be non-negative")
    if invalid_fraction < 0 or invalid_fraction > 1:
        raise ValueError("invalid_fraction must be in [0, 1]")
    approx_flags = dict(approx_flags or {})
    manifest: dict[str, object] = {
        "config_sha256": config_digest(config),
        "seed_sequence_root": seed_root,
        "seed_namespace": seed_namespace,
        "mse_kind": mse_kind,
        "n_clipped": int(n_clipped),
        "invalid_fraction": float(invalid_fraction),
        "stochastic_warning": bool(stochastic_warning),
        "approx_flags": approx_flags,
        "goodhart_caveats": list(goodhart_caveats),
        "cryptographic_signature": None,
    }
    manifest["content_sha256"] = canonical_digest(manifest)
    return manifest
