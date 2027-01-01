import numpy as np
import pytest

from bsmc_engine.core.gradient_adapter import (
    AdapterUnavailableError,
    KEY_LINEAGE_MODE,
    GradientAdapterSpec,
    GradientSamplerAdapter,
    UnverifiedTelemetryError,
    _optional_array_count,
    quarantine_diagnostics,
    require_numpyro_telemetry,
)


def test_missing_optional_adapter_skips_cleanly(monkeypatch):
    import bsmc_engine.core.gradient_adapter as gradient_adapter

    monkeypatch.setattr(gradient_adapter, "adapter_available", lambda: False)
    spec = GradientAdapterSpec(
        model_spec={"name": "gaussian"},
        prior_spec={"mean": 0.0, "variance": 1.0},
        data_ref="observations:in-memory",
        seed=12345,
    )
    adapter = GradientSamplerAdapter(spec)
    with pytest.raises(AdapterUnavailableError, match="JAX/NumPyro"):
        adapter.run(draws=10, warmup=5)


def test_gradient_diagnostics_map_to_quarantine_fields():
    quarantine = quarantine_diagnostics({
        "divergences": 2,
        "nan_gradients": 1,
        "inf_gradients": 0,
        "clipping_count": 3,
        "adaptation_warning": True,
        "total_draws": 100,
    })
    assert quarantine["n_clipped"] == 4
    assert quarantine["invalid_fraction"] == 0.06
    assert quarantine["stochastic_warning"] is True
    assert quarantine["divergence_count"] == 2


def test_gradient_spec_hash_contains_effective_math_contract():
    spec = GradientAdapterSpec(
        model_spec={"name": "gaussian", "noise_variance": 1.0},
        prior_spec={"family": "normal", "mean": 0.0, "variance": 1.0},
        data_ref="observations:in-memory",
        seed=12345,
        parameter_shape=(2,),
        dtype="float64",
        transforms={"theta": "identity"},
        key_lineage=(12345, 7),
    )
    digest = spec.spec_sha256()
    assert len(digest) == 64
    assert spec.mathematical_spec()["sampler_class"] == "hmc_nuts"
    assert spec.mathematical_spec()["coupled_or_shared_key"] is False
    assert spec.mathematical_spec()["key_lineage_mode"] == "metadata_only"


@pytest.mark.parametrize(
    "field",
    ["divergences", "nan_gradients", "inf_gradients", "clipping_count", "total_draws", "adaptation_warning"],
)
def test_missing_or_none_diagnostic_is_rejected(field):
    diagnostics = {
        "divergences": 0,
        "nan_gradients": 0,
        "inf_gradients": 0,
        "clipping_count": 0,
        "adaptation_warning": False,
        "total_draws": 100,
    }
    diagnostics.pop(field)
    with pytest.raises(ValueError, match=field):
        quarantine_diagnostics(diagnostics)

    diagnostics[field] = None
    with pytest.raises(ValueError, match=field):
        quarantine_diagnostics(diagnostics)


@pytest.mark.parametrize(
    "field",
    ["divergences", "nan_gradients", "inf_gradients", "clipping_count", "total_draws"],
)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_gradient_or_clipping_diagnostic_is_rejected(field, value):
    diagnostics = {
        "divergences": 0,
        "nan_gradients": 0,
        "inf_gradients": 0,
        "clipping_count": 0,
        "adaptation_warning": False,
        "total_draws": 100,
    }
    diagnostics[field] = value
    with pytest.raises(ValueError, match=field):
        quarantine_diagnostics(diagnostics)


def test_numpyro_boolean_diverging_array_is_counted_without_numeric_coercion():
    assert _optional_array_count(
        {"diverging": np.array([False, True, True, False])},
        "diverging",
        allow_boolean=True,
    ) == 2

    with pytest.raises(ValueError, match="finite integer counts"):
        _optional_array_count(
            {"nan_gradients": np.array([False, True])},
            "nan_gradients",
        )


def test_stock_numpyro_extra_fields_fail_closed_when_telemetry_is_absent():
    stock_fields = {"diverging": np.array([False, True], dtype=bool)}
    with pytest.raises(
        UnverifiedTelemetryError,
        match="nan_gradients, inf_gradients, clipping_count, adaptation_warning",
    ):
        require_numpyro_telemetry(stock_fields)


def test_key_lineage_is_explicitly_metadata_only():
    assert KEY_LINEAGE_MODE == "metadata_only"
