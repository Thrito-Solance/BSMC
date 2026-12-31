import numpy as np
import pytest

from bsmc_engine.core.distributions import DirichletPrior, simplex_project
from bsmc_engine.core.likelihoods import gaussian_cdf, gaussian_log_likelihood
from bsmc_engine.core.lhs import LHSSpec, lhs, log_proposal
from bsmc_engine.core.mlmc import coupled_mlmc, lagrange_N_l, mlmc_mse_kind
from bsmc_engine.core.sampler import metropolis_hastings
from bsmc_engine.core.convergence import ess
from bsmc_engine.core.gating import GateError, aggregate_gates, static_gate
from bsmc_engine.main import load_config, run
from bsmc_engine.utils.rng import StreamSpawn


def test_nan_likelihood_rejected():
    with pytest.raises(ValueError):
        gaussian_log_likelihood(np.array([np.nan]), 0.0, 1.0)


def test_off_simplex_projected_and_strictly_positive():
    projected = simplex_project(np.array([1.0, -3.0, 2.0]))
    assert np.isclose(projected.sum(), 1.0)
    assert np.all(projected >= 0)
    assert np.all(projected > 0)


def test_dirichlet_sampling_stays_on_simplex():
    prior = DirichletPrior(np.array([1.0, 2.0, 3.0]))
    samples = prior.sample(np.random.default_rng(7), 20)
    assert np.allclose(samples.sum(axis=1), 1.0)


def test_gaussian_cdf_is_finite():
    cdf = gaussian_cdf(np.array([-1.0, 0.0, 1.0]), 0.0, 1.0)
    assert np.all(np.isfinite(cdf))
    assert np.all((cdf >= 0) & (cdf <= 1))


def test_lhs_modes_and_proposal():
    random = lhs(LHSSpec(3, 8, "random"), np.random.default_rng(1))
    centered = lhs(LHSSpec(3, 8, "centered"), np.random.default_rng(1))
    assert random.shape == (8, 3)
    assert centered.shape == (8, 3)
    assert np.allclose(centered[:, 0], np.sort(centered[:, 0]))
    assert log_proposal(random) == 0.0


def test_broken_coupling_must_be_single_paired_call():
    calls = 0
    def coupler(level, rng):
        nonlocal calls
        calls += 1
        return float(level + 1), float(level)
    estimate, levels, mse = coupled_mlmc(coupler, 2, np.array([3, 3]), np.random.default_rng(4))
    assert calls == 6
    assert estimate == pytest.approx(2.0)
    assert len(levels) == 2
    assert mse is None


def test_mlmc_explicit_bias_squared_is_added_to_variance():
    def coupler(level, rng):
        return float(level + 2), float(level)
    _, _, variance_only = coupled_mlmc(coupler, 2, np.array([3, 3]), np.random.default_rng(4))
    _, _, full_mse = coupled_mlmc(
        coupler,
        2,
        np.array([3, 3]),
        np.random.default_rng(4),
        bias_squared=0.25,
    )
    assert variance_only is None
    assert full_mse == pytest.approx(0.25)
    assert mlmc_mse_kind(None) == "variance_only"
    assert mlmc_mse_kind(0.25) == "variance_plus_bias_squared"


def test_spawn_keys_do_not_collide_across_domains_or_indices():
    spawn = StreamSpawn(123)
    a = spawn.spawn("model", 0)
    b = spawn.spawn("model", 0)
    c = spawn.spawn("model", 1)
    d = spawn.spawn("likelihood", 0)
    assert np.array_equal(a.random(10), b.random(10))
    assert not np.array_equal(c.random(10), d.random(10))


def test_boundary_clipping_is_counted():
    from bsmc_engine.core.calibration import log_loss
    loss, dropped = log_loss(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(loss)
    assert dropped == 2


def test_saddle_ambiguity_does_not_impute_contour():
    from bsmc_engine.core.contour_search import ContourError, resolve_saddle_case_5_10, validate_axes
    with pytest.raises(ContourError):
        validate_axes(np.array([0.0, 2.0, 1.0]), np.array([0.0, 1.0]))
    result = resolve_saddle_case_5_10(np.array([5.0, 10.0]), np.array([0.1, 0.1]), np.array([0.2, 0.2]))
    assert result.shape == (2,)


def test_deterministic_two_run_smoke():
    config = load_config("bsmc_engine/config/default_config.yaml")
    config.update(draws=100, chains=2)
    first = run(config)
    second = run(config)
    assert first == second


def test_ar1_high_autocorrelation_has_low_ess():
    rng = np.random.default_rng(2026)
    n = 2000
    chain = np.empty(n)
    chain[0] = 0.0
    rho = 0.95
    for i in range(1, n):
        chain[i] = rho * chain[i - 1] + rng.normal()
    estimate = ess(chain.reshape(1, n, 1))[0]
    assert estimate < n / 5


def test_missing_dependency_gate_via_probe(monkeypatch):
    gate = static_gate("copula", True, ("numpy", "missing-bsmc-dependency"))

    def probe(requirement):
        return requirement == "numpy"

    with pytest.raises(GateError, match="missing-bsmc-dependency"):
        aggregate_gates([gate], probe=probe)
