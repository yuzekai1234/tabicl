"""A800. python -m pytest tests/test_rars_pooled_risk.py"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_pooled_risk import local_risk, risks


# ---- Mass conservation, training-only moments, and robustness to ties
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("n", [3, 8, 109, 512])
def test_risk_prediction(absolute: bool, n: int) -> None:
    rng = np.random.default_rng(142)
    z = rng.normal(size=n).round(1)
    e = rng.normal(size=n) * (1.+np.abs(z))
    x = np.r_[z, z]
    r, s = local_risk(x, e, absolute)
    np.testing.assert_allclose(np.mean(r), np.mean(e**2))
    assert np.isfinite(r).all() and r.min() >= 0 and 0. <= s <= 1.
    modified, alternative = local_risk(np.r_[x, -1.e3, 1.e3], e, absolute)
    np.testing.assert_allclose(modified[:n], r)
    assert alternative == s
    order = rng.permutation(n)
    alt, _ = local_risk(np.r_[z[order], z], -3.*e[order], absolute)
    np.testing.assert_allclose(alt, r*9.)


def test_constant_and_groupwise_scale() -> None:
    x = np.repeat(np.arange(4.), 100)
    small, large = local_risk(np.r_[x, 0., 3.], x+1.)
    assert large == 1.
    np.testing.assert_allclose(small, [1., 16.])
    zeros = np.zeros(101)
    assert local_risk(zeros, zeros[:-1])[0].item() == 0.
    no_groups, strength = local_risk(zeros, np.arange(100.))
    assert not strength
    np.testing.assert_allclose(no_groups, [np.mean(np.arange(100.)**2)])
    with pytest.raises(ValueError):
        local_risk(x, x)
    signals, values = risks(dict(logit=np.r_[x, 1.], width=np.r_[x*x, 2.]), x)
    assert len(signals) == 6 and len(values) == 4
