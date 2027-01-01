"""Thin optional JAX/NumPyro gradient-sampler adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import math
import numbers
from typing import Callable, Mapping

import numpy as np

from .provenance import build_run_manifest, canonical_digest

KEY_LINEAGE_MODE = "metadata_only"
REQUIRED_NUMPYRO_EXTRA_FIELDS = (
    "diverging",
    "nan_gradients",
    "inf_gradients",
    "clipping_count",
    "adaptation_warning",
)


class AdapterUnavailableError(RuntimeError):
    pass


class UnverifiedTelemetryError(ValueError):
    pass


@dataclass(frozen=True)
class GradientAdapterSpec:
    model_spec: Mapping[str, object]
    prior_spec: Mapping[str, object]
    data_ref: str
    seed: int
    sampler_class: str = "hmc_nuts"
    mode: str = "adapted_gradient"
    parameter_shape: tuple[int, ...] = (1,)
    dtype: str = "float64"
    transforms: Mapping[str, str] | None = None
    seed_namespace: str = "bsmc-v1:gradient"
    key_lineage: tuple[int, ...] | None = None
    coupled_or_shared_key: bool = False

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.sampler_class not in {"hmc_nuts", "adapted_gradient"}:
            raise ValueError("unsupported sampler_class")
        if self.mode not in {"adapted_gradient", "hmc_nuts"}:
            raise ValueError("unsupported adapter mode")
        if not isinstance(self.data_ref, str) or not self.data_ref:
            raise ValueError("data_ref must be a non-empty string")
        if not all(isinstance(size, int) and size > 0 for size in self.parameter_shape):
            raise ValueError("parameter_shape entries must be positive")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")

    def mathematical_spec(self) -> dict[str, object]:
        return {
            "model_spec": dict(self.model_spec),
            "prior_spec": dict(self.prior_spec),
            "data_ref": self.data_ref,
            "sampler_class": self.sampler_class,
            "mode": self.mode,
            "parameter_shape": list(self.parameter_shape),
            "dtype": self.dtype,
            "transforms": dict(self.transforms or {}),
            "seed_namespace": self.seed_namespace,
            "key_lineage": list(self.key_lineage or (self.seed,)),
            "key_lineage_mode": KEY_LINEAGE_MODE,
            "coupled_or_shared_key": bool(self.coupled_or_shared_key),
        }

    def spec_sha256(self) -> str:
        return canonical_digest(self.mathematical_spec())


@dataclass(frozen=True)
class GradientAdapterResult:
    draws: np.ndarray
    diagnostics: dict[str, object]
    manifest: dict[str, object]


def adapter_available() -> bool:
    try:
        import_module("jax")
        import_module("numpyro")
        return True
    except (ImportError, ModuleNotFoundError):
        return False


def quarantine_diagnostics(diagnostics: Mapping[str, object]) -> dict[str, object]:
    required_counts = ("divergences", "nan_gradients", "inf_gradients", "clipping_count")
    counts = {
        name: _required_count(diagnostics, name)
        for name in required_counts
    }
    divergence_count = counts["divergences"]
    nan_gradient_count = counts["nan_gradients"]
    inf_gradient_count = counts["inf_gradients"]
    clipping_count = counts["clipping_count"]
    adaptation_warning = diagnostics.get("adaptation_warning")
    if not isinstance(adaptation_warning, (bool, np.bool_)):
        raise ValueError("adaptation_warning must be present and boolean")
    n_clipped = nan_gradient_count + inf_gradient_count + clipping_count
    total_draws = _required_count(diagnostics, "total_draws", positive=True)

    invalid_fraction = min(
        1.0,
        (divergence_count + n_clipped) / float(total_draws),
    )
    return {
        "n_clipped": n_clipped,
        "invalid_fraction": invalid_fraction,
        "stochastic_warning": adaptation_warning or divergence_count > 0,
        "divergence_count": divergence_count,
    }


def require_numpyro_telemetry(extra: Mapping[str, object]) -> None:
    missing = [field for field in REQUIRED_NUMPYRO_EXTRA_FIELDS if field not in extra or extra[field] is None]
    if missing:
        raise UnverifiedTelemetryError(
            "NumPyro extra_fields missing required telemetry: " + ", ".join(missing)
        )


def _required_count(
    diagnostics: Mapping[str, object],
    field: str,
    *,
    positive: bool = False,
) -> int:
    if field not in diagnostics or diagnostics[field] is None:
        raise ValueError(f"{field} diagnostic is missing")
    value = diagnostics[field]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field} diagnostic must be a finite integer count")
    if not math.isfinite(float(value)) or int(value) != value:
        raise ValueError(f"{field} diagnostic must be a finite integer count")
    result = int(value)
    if result < 0 or (positive and result == 0):
        requirement = "positive" if positive else "non-negative"
        raise ValueError(f"{field} diagnostic must be {requirement}")
    return result


def _optional_array_count(
    extra: Mapping[str, object],
    field: str,
    *,
    allow_boolean: bool = False,
) -> int | None:
    if field not in extra:
        return None
    values = np.asarray(extra[field])
    if values.size == 0:
        raise ValueError(f"{field} diagnostic must contain finite integer counts")
    if allow_boolean and np.issubdtype(values.dtype, np.bool_):
        return int(np.count_nonzero(values))
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"{field} diagnostic must contain finite integer counts")
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError(f"{field} diagnostic must contain finite non-negative integer counts")
    return int(np.sum(values))


class GradientSamplerAdapter:
    """Run NumPyro only when explicitly requested and installed."""

    def __init__(self, spec: GradientAdapterSpec, potential_fn: Callable | None = None):
        self.spec = spec
        self.potential_fn = potential_fn

    def run(
        self,
        *,
        draws: int,
        warmup: int,
        config: Mapping[str, object] | None = None,
    ) -> GradientAdapterResult:
        if draws <= 0 or warmup < 0:
            raise ValueError("draws must be positive and warmup non-negative")
        if not adapter_available():
            raise AdapterUnavailableError("JAX/NumPyro optional adapter is unavailable")
        if self.potential_fn is None:
            raise AdapterUnavailableError("a potential_fn is required for this thin adapter")

        jax = import_module("jax")
        numpyro = import_module("numpyro")
        numpyro_infer = import_module("numpyro.infer")

        rng_key = jax.random.PRNGKey(self.spec.seed)
        nuts = numpyro_infer.NUTS(potential_fn=self.potential_fn)
        sampler = numpyro_infer.MCMC(
            nuts,
            num_warmup=warmup,
            num_samples=draws,
            progress_bar=False,
        )
        sampler.run(rng_key)
        extra = sampler.get_extra_fields(group_by_chain=True)
        require_numpyro_telemetry(extra)
        samples = np.asarray(sampler.get_samples(group_by_chain=True))

        divergences = _optional_array_count(extra, "diverging", allow_boolean=True)
        diagnostics = {
            "divergences": divergences,
            "nan_gradients": _optional_array_count(extra, "nan_gradients"),
            "inf_gradients": _optional_array_count(extra, "inf_gradients"),
            "clipping_count": _optional_array_count(extra, "clipping_count"),
            "adaptation_warning": extra.get("adaptation_warning"),
            "total_draws": int(np.asarray(samples).size // int(np.prod(self.spec.parameter_shape))),
        }
        quarantine = quarantine_diagnostics(diagnostics)

        config_payload = dict(config or {})
        manifest = build_run_manifest(
            config=config_payload,
            seed_root=self.spec.seed,
            seed_namespace=self.spec.seed_namespace,
            mse_kind="variance_only",
            n_clipped=quarantine["n_clipped"],
            invalid_fraction=quarantine["invalid_fraction"],
            stochastic_warning=quarantine["stochastic_warning"],
            approx_flags={
                "approx_crn_comparison": bool(self.spec.coupled_or_shared_key),
                "exact_mh_or_jitter_zero": False,
            },
            goodhart_caveats=(
                "adapted-gradient diagnostics are not exact MH guarantees",
                "coupled/shared-key CRN comparisons are approximate",
                "key_lineage and seed_namespace are metadata only; RNG key uses seed only",
            ),
        )
        manifest["schema_version"] = 1
        manifest["mathematical_spec"] = self.spec.mathematical_spec()
        manifest["key_lineage_mode"] = KEY_LINEAGE_MODE
        manifest["sampler_tag"] = self.spec.sampler_class
        manifest["adapted_gradient"] = True
        manifest["mathematical_spec_sha256"] = self.spec.spec_sha256()
        manifest["content_sha256"] = canonical_digest(
            {key: value for key, value in manifest.items() if key != "content_sha256"}
        )
        return GradientAdapterResult(
            draws=samples,
            diagnostics={
                **diagnostics,
                **quarantine,
            },
            manifest=manifest,
        )
