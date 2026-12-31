import json
from pathlib import Path

import numpy as np
import pytest

from bsmc_engine.core.calibration import log_loss
from bsmc_engine.core.copula_likelihood import clayton_log_density
from bsmc_engine.core.contour_search import resolve_saddle_case_5_10
from bsmc_engine.core.convergence import ess
from bsmc_engine.core.mlmc import coupled_mlmc


FIXTURE_DIR = Path(__file__).with_name("fixtures")


def load_fixture(name: str) -> dict:
    fixture = json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))
    if fixture.get("schema_version") != 1:
        raise AssertionError("unsupported fixture schema")
    return fixture


def test_variance_only_fixture_replay():
    fixture = load_fixture("confirmed_mlmc_variance_only.json")
    def coupler(level, rng):
        return float(level + 1), float(level)
    _, _, mse = coupled_mlmc(
        coupler,
        fixture["inputs"]["levels"],
        np.array(fixture["inputs"]["N_l"]),
        np.random.default_rng(7),
    )
    assert mse is fixture["expected"]["mse"]


def test_ar1_fixture_replay():
    fixture = load_fixture("ar1_rho_095.json")
    rng = np.random.default_rng(fixture["inputs"]["seed"])
    n = fixture["inputs"]["n"]
    rho = fixture["inputs"]["rho"]
    chain = np.empty(n)
    chain[0] = 0.0
    for i in range(1, n):
        chain[i] = rho * chain[i - 1] + rng.normal()
    value = ess(chain.reshape(1, n, 1))[0]
    assert value < fixture["expected"]["ess_less_than"]


def test_clipped_fixture_replay():
    fixture = load_fixture("n_clipped_positive.json")
    loss, n_clipped = log_loss(
        np.array(fixture["inputs"]["y"]),
        np.array(fixture["inputs"]["p"]),
        fixture["inputs"]["clip"],
    )
    assert n_clipped == fixture["expected"]["n_clipped"]
    assert bool(np.isfinite(loss)) is bool(fixture["expected"]["loss_finite"])


def test_clayton_guard_fixture_replay():
    fixture = load_fixture("clayton_guard_rejection.json")
    u = np.full((5, fixture["inputs"]["d"]), fixture["inputs"]["u"])
    with pytest.raises(FloatingPointError):
        clayton_log_density(u, fixture["inputs"]["theta"])


def test_saddle_fixture_replay():
    fixture = load_fixture("saddle_tie_grid.json")
    result = resolve_saddle_case_5_10(
        np.array(fixture["inputs"]["center"]),
        np.array(fixture["inputs"]["step5"]),
        np.array(fixture["inputs"]["step10"]),
    )
    assert list(result.shape) == fixture["expected"]["same_shape"]
