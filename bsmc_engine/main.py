"""Command-line entry point for a deterministic smoke run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from .core.convergence import ess, rhat
from .core.sampler import metropolis_hastings
from .models.example_model import ExampleGaussianModel
from .utils.rng import StreamSpawn
from .core.mlmc import mlmc_mse_kind
from .core.provenance import build_run_manifest


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    return config


def run(config: dict) -> dict:
    seed = int(config.get("seed", 12345))
    draws = int(config.get("draws", 1000))
    chain_count = int(config.get("chains", 2))
    if seed < 0 or draws <= 0 or chain_count <= 1:
        raise ValueError("seed must be non-negative, draws positive, and chains >= 2")
    model = ExampleGaussianModel()
    observations = np.array([0.0, 0.5, 1.0])
    chains = []
    for chain in range(chain_count):
        rng = StreamSpawn(seed).spawn("sampler", chain)
        target = lambda parameters: model.log_likelihood(parameters, observations)
        chains.append(metropolis_hastings(target, np.array([0.0]), draws, rng))
    chain_array = np.stack(chains, axis=0)
    ess_values = ess(chain_array)
    result = {
        "rhat": rhat(chain_array),
        "ess": ess_values,
        "mean": float(np.mean([np.mean(c) for c in chains])),
    }
    result["provenance"] = build_run_manifest(
        config=config,
        seed_root=seed,
        seed_namespace="bsmc-v1:sampler",
        mse_kind=mlmc_mse_kind(None),
        n_clipped=0,
        invalid_fraction=0.0,
        stochastic_warning=False,
        approx_flags={
            "approx_crn_comparison": False,
            "exact_mh_or_jitter_zero": True,
        },
        goodhart_caveats=("ESS is not rank-normalized; no MLMC bias certified.",),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a deterministic BSMC example")
    parser.add_argument("--config", default="bsmc_engine/config/default_config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    result = run(config)
    print(result)


if __name__ == "__main__":
    main()
