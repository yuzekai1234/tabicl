"""After-scoring regression diagnostics. Run on A800 via python -m pytest tests/test_rars_regression_losses.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_rars_regression import BASES, _contrast, _losses, validate_loss_report
import study_rars_dev_fusion as development


# ---- Prediction variance, signed improvement and tail counters
def test_loss_components_and_population_dispersion():
    truth = np.arange(101, dtype=float)
    baseline = np.stack([truth + shift for shift in (-3, 1, 2)])
    after = np.stack([truth.copy()] * 3)
    after[:, -3:] += [4, 6, 8]
    before = _losses(baseline, truth)
    assert before[1] == pytest.approx(np.var(baseline, axis=0).mean() / truth.var())
    stats = _contrast(_losses(after, truth), before)
    assert stats["variance_reduction"] == pytest.approx(before[1])
    assert stats["frac_harm"] == pytest.approx(3 / 101)
    assert stats["top"] == 2
    assert stats["top_harm"] == pytest.approx((36 + 64 - 2 * 14 / 3) / (101 * truth.var()))
    assert stats["gain"] - stats["harm"] == pytest.approx(stats["r2_delta"])


def test_diagnostics_reject_missing_variation_and_bad_shapes():
    with pytest.raises(ValueError, match="varying target"):
        _losses(np.ones((3, 5)), np.zeros(5))
    with pytest.raises(ValueError, match="Unpaired"):
        _losses(np.ones((3, 5)), np.arange(4))
    t = np.arange(4)
    fixed = _losses(t[None], t)
    assert fixed[1] == 0
    assert _contrast(fixed, fixed)["frac_gain"] == 0


def test_diagnostics_reconcile_with_main_r2():
    labels = dict(suite="talent", protocol="paper", name="sample")
    ref = pd.DataFrame([dict(**labels, method=m, r2=.8 if m == "ours" else .7) for m in ("ours", *BASES)])
    detail = _contrast((np.array([.1, .3]), 0.), (np.array([.3, .3]), 0.))
    data = pd.DataFrame([dict(**labels, vs=m, **detail) for m in BASES])
    report = SimpleNamespace(tables=ref)
    validate_loss_report(data, report)
    data.loc[0, "top_gain"] = 1.
    with pytest.raises(ValueError, match="tail"):
        validate_loss_report(data, report)


# ---- The exploratory fusion study is restricted to development data
def test_exploratory_fusion_respects_agreement_and_limits():
    center = np.array([1., 1., 2., 5.])
    prior = np.array([2., 0., 2., 4.])
    final = np.array([4., 2., 2., 4.])
    choices = development._corrections(center, prior, final, .5)
    assert np.array_equal(choices["median"], [2., 1., 2., 4.])
    assert np.array_equal(choices["cap"], [2.5, 1.5, 2., 4.])
    assert np.allclose(choices["shrink"], [2.8, 1., 2., 4.])
    assert np.all(np.abs(choices["soft"] - choices["median"]) <= .5)
    assert all(np.isfinite(v).all() for v in development._corrections(center, prior, final, 0.).values())


@pytest.mark.parametrize("suite", ["check", "talent", "tabarena"])
@pytest.mark.parametrize("local", [False, True])
def test_exploratory_analysis_refuses_non_development_reports(monkeypatch, suite, local):
    record = SimpleNamespace(tables=pd.DataFrame(dict(suite=["dev", "tune", suite])))
    monkeypatch.setattr(development, "review", lambda run: record)
    with pytest.raises(ValueError, match="Development data only"):
        development._evaluate("other", "paper", {} if local else None)


def test_local_calibration_odds_and_equal_endpoints():
    early = np.array([0., 0., 0., 0., 7.])
    reader = np.array([2., 2., 2., 2., 7.])
    frozen = np.array([1., 1., 0., 2., 7.])
    noise = np.array([.5, 3., 1., 2., 7.])
    risk, bias, both = development._adjust(early, reader, frozen, noise, np.ones(5))
    np.testing.assert_allclose(risk, [4./3., .5, 0., 2., 7.])
    np.testing.assert_allclose(bias, [1.5, 1.5, 0., 3., 7.])
    np.testing.assert_allclose(both, [2., .75, 0., 3., 7.])
    with pytest.raises(ValueError, match="Invalid relative noise"):
        development._adjust(early, reader, frozen, -noise, np.ones(5))


def test_neighbors_use_only_calibration_residuals():
    k = development.NEIGHBORS
    x = torch.tensor([0.] * k + [10.] * k)[:, None]
    errors = torch.tensor([-1.] * k + [-3., 3.] * (k // 2))
    queries = torch.tensor([[2.], [8.]])
    noise, bias = development._residuals(x, queries, errors)
    np.testing.assert_allclose(noise, [.6, 1.4])
    np.testing.assert_allclose(bias, [-1., 0.])
    # Repeating or reordering other queries cannot change the estimate.
    noise2, bias2 = development._residuals(x, queries.flip(0).repeat(260, 1), errors)
    np.testing.assert_array_equal(noise2[-2:], noise[::-1])
    np.testing.assert_array_equal(bias2[:2], bias[::-1])
    zeros = development._residuals(x, queries, torch.zeros_like(errors))
    np.testing.assert_array_equal(zeros[0], np.ones(2))
    np.testing.assert_array_equal(zeros[1], np.zeros(2))


def test_fit_local_error_weight_inside_each_receiving_fold():
    m = development.NEIGHBORS + 1
    x = torch.tensor(([0.] * m + [4.] * m) * 2)[:, None]
    order = torch.arange(len(x))
    high = torch.tensor(([1.] * m + [3.] * m) * 2)
    assert development._local_share(x, high, order) == pytest.approx(1.)
    assert development._local_share(x, torch.ones(len(x)), order) == 0.
    # Fold-specific constants must not act like local differences.
    distinct = torch.tensor([1.] * (2 * m) + [3.] * (2 * m))
    assert development._local_share(x, distinct, order) == 0.
    assert development._local_share(x[:30], high[:30], order[:30]) == 0.
    # With the same residual distribution at both locations, leaving out
    # the target produces an anticorrelated contrast instead of a spurious gain.
    balanced = torch.arange(len(x)) % m
    assert development._local_share(x, balanced, order) == 0.
