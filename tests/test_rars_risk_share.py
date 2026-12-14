"""A800. python -m pytest tests/test_rars_risk_share.py"""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_risk_share import correlated, error_moments, rules


# ---- Reference integration and scale invariance
@pytest.mark.parametrize("mode", ["independent", "midpoint", "parallel", "uniform"])
def test_rars_covariance_limits(mode: str) -> None:
    a = np.array([1., 2., 0., 0., 3., 1.e-15])
    b = np.array([1., 0., 2., 0., 2., 1.e-10])
    x = correlated(a, b, mode)
    np.testing.assert_allclose(x[:4], [.5, 1., 0., .5])
    np.testing.assert_allclose(x, 1.-correlated(b, a, mode), atol=1.e-15)
    np.testing.assert_allclose(x, correlated(8.*a, 8.*b, mode))
    assert np.all((x >= 0.) & (x <= 1.))


def test_rars_uniform_integral() -> None:
    a = np.array([.1, 1., 1.5, 3.7, 20.])
    b = 2.*np.ones_like(a)
    c = np.minimum(a, b)*((.5+np.arange(10000))[:, None]/10000.)
    direct = ((a-c)/(a+b-2.*c)).mean(0)
    np.testing.assert_allclose(correlated(a, b, "uniform"), direct, rtol=2.e-8)


def test_rars_risk_concentration() -> None:
    x = np.zeros(32)
    moments, stats = error_moments(x)
    assert moments["absolute"] == stats["h"] == 0.
    x[0] = 9.
    moments, stats = error_moments(x)
    assert stats["effective"] == stats["maximum"] == stats["h"] == 1.
    assert moments["concentration"] == moments["absolute"]
    x[:] = -1.
    assert error_moments(x)[1]["effective"] == 32.


def test_rars_absorbed_cap() -> None:
    e = np.arange(1., 19.) / 19.
    risks, _ = error_moments(e)
    read = SimpleNamespace(order=e, risk=np.sqrt(risks["second"]), disagreement=e.copy())
    w = e.copy()[::-1]
    result = rules(w, read, risks)
    changed = rules(w[3:], SimpleNamespace(order=e, risk=read.risk, disagreement=e[3:]), risks)
    for name, x in result.items():
        np.testing.assert_array_equal(x[3:], changed[name])
        assert np.all((x >= 0.) & (x <= 1.))
    np.testing.assert_allclose(result["locked"], result["second_independent_total"])


def test_rars_covariance_invalid() -> None:
    with pytest.raises(ValueError):
        correlated(np.array([1., -1.]), np.ones(2), "uniform")
    with pytest.raises(ValueError):
        error_moments(np.array([0., np.inf]))
