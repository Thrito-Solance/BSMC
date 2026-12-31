import numpy as np
import pytest

from bsmc_engine.core.gating import GateError, aggregate_gates, static_gate
from bsmc_engine.core.provenance import build_run_manifest
from bsmc_engine.core.sampler import metropolis_hastings
from bsmc_engine.core.thermostat import EpistemicThermostat, ThermostatState
from bsmc_engine.core.voi_scheduler import rank_escalation


def test_thermostat_escalation_caps_and_cooldown():
    thermostat = EpistemicThermostat(escalation_cap=2, cooldown=2)
    state, routes = thermostat.observe({"mse_kind": "variance_only"})
    assert state == ThermostatState.ESCALATED
    assert routes[0].route == "contour_check"
    state, routes = thermostat.observe({"mse_kind": "variance_only"})
    assert routes == []
    state, routes = thermostat.observe({"tail_stress_flag": True, "coordination": 0.8, "regime": "tail"})
    assert routes == []
    state, routes = thermostat.observe({"mse_kind": "variance_only"})
    assert state == ThermostatState.ABSTAIN_OR_QUARANTINE


def test_variance_only_routes_to_contour_without_bias():
    thermostat = EpistemicThermostat(escalation_cap=3, cooldown=0)
    state, routes = thermostat.observe({"mse_kind": "variance_only"})
    assert state == ThermostatState.ESCALATED
    assert routes[0].metadata_dict()["reason"] == "mlmc_bias_uncertified"


def test_missing_dependency_gate(monkeypatch):
    gate = static_gate("copula", True, ("numpy", "missing-bsmc-dependency"))
    with pytest.raises(GateError, match="missing-bsmc-dependency"):
        aggregate_gates([gate], probe=lambda requirement: requirement == "numpy")


def test_voi_fallback_is_deterministic():
    order, certified = rank_escalation(
        np.array([np.nan, 0.5, 0.2]),
        cost_weight=1.0,
        stochastic_warning=True,
    )
    assert np.array_equal(order, np.arange(3))
    assert certified is False
    order, certified = rank_escalation(
        np.array([0.2, 0.8]),
        cost_weight=1.0,
        stochastic_warning=True,
        crossover_proximity=np.array([0.9, 0.1]),
    )
    assert np.array_equal(order, np.array([1, 0]))
    assert certified is False


def test_provenance_is_content_hashed_and_censored_fields_visible():
    manifest = build_run_manifest(
        config={"seed": 12345, "draws": 100},
        seed_root=12345,
        seed_namespace="bsmc-v1:sampler",
        mse_kind="variance_only",
        n_clipped=2,
        invalid_fraction=0.25,
        stochastic_warning=True,
        approx_flags={"approx_crn_comparison": True},
        goodhart_caveats=("n_clipped is not a quality score",),
    )
    assert len(manifest["config_sha256"]) == 64
    assert len(manifest["content_sha256"]) == 64
    assert manifest["n_clipped"] == 2
    assert manifest["cryptographic_signature"] is None


def test_zero_jitter_preserves_exact_deterministic_mh_path():
    rng = np.random.default_rng(91)
    first = metropolis_hastings(
        lambda x: -0.5 * float(np.dot(x, x)),
        np.array([0.0]),
        50,
        rng,
        proposal_scale=0.2,
        jitter_scale=0.0,
    )
    rng = np.random.default_rng(91)
    second = metropolis_hastings(
        lambda x: -0.5 * float(np.dot(x, x)),
        np.array([0.0]),
        50,
        rng,
        proposal_scale=0.2,
        jitter_scale=0.0,
    )
    assert np.array_equal(first, second)
