# BSMC

BSMC is a system-agnostic Bayesian Stochastic Monte Carlo engine with explicit
random-number streams, sampling and convergence utilities, and provenance-aware
results.

## Python engine

The package requires Python 3.10 or newer. Install it from the repository root
with its declared dependencies:

```sh
python -m pip install -e .
```

Run the example CLI (using `bsmc_engine/config/default_config.yaml` by default):

```sh
python -B -m bsmc_engine.main
```

To select another configuration, pass `--config` followed by its repository
path. Verify the Python suite from the repository root with:

```sh
python -B -m pytest -p no:cacheprovider
```

## Optional integrations

The core package declares NumPy, SciPy, PyYAML, and pytest. The gradient-sampler
adapter is an optional boundary for JAX and NumPyro; those packages are not
required for the core engine. Live HMC/NUTS execution requires those external
packages and is not established by the core test command.

## Lean policy model

`lean_auditor/` contains a Lean 4 model of selected provenance and
gradient-adapter policies. With Lean/Lake available, build it from that
directory using `lake build`. The proofs concern the Lean model; they do not
prove Python/Lean correspondence or external sampler behavior.

## Snapshot boundary

`v0.1.0-audit-snapshot` remains anchored to the audited checkpoint. This README
is a later documentation change, not part of that tag. The snapshot does not
claim live JAX/NumPyro execution or a proof that the Python implementation
matches the Lean model.
