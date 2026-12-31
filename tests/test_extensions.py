import numpy as np
import pytest

from bsmc_engine.core.copula_likelihood import clayton_log_density
from bsmc_engine.core.paraconsistent import GlutHistoryBuffer, TruthVal, bounded_penalty, classify_clash
from bsmc_engine.core.sobol import centered_saltelli


def test_clayton_high_dim_overflow_is_explicit():
    u = np.full((5, 128), 0.5)
    with pytest.raises(FloatingPointError):
        clayton_log_density(u, 1e6)


def test_clayton_large_but_safe_value_is_finite():
    u = np.array([[0.2, 0.8], [0.4, 0.6]])
    value = clayton_log_density(u, 10.0)
    assert np.isfinite(value)


def test_paraconsistent_clash_and_bounded_penalty():
    assert classify_clash(TruthVal(1.0, 1.0))
    history = GlutHistoryBuffer(capacity=2, penalty=0.7)
    history.add(TruthVal(1.0, 1.0))
    history.add(TruthVal(1.0, 1.0))
    history.add(TruthVal(0.0, 0.0))
    penalty = bounded_penalty(history)
    assert 0 <= penalty <= 0.7


def test_sobol_nan_mask_and_no_dead_ba():
    YA = np.array([[1.0, np.nan], [2.0, 2.0], [3.0, 3.0]])
    YB = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    YAB = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    YBA = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    s1, st = centered_saltelli(YA, YB, YAB, YBA)
    assert np.isfinite(s1[0])
    assert np.isfinite(s1[1])
