"""Unit checks for a subcontext entirely contained in A. Run only on A800."""

import numpy as np
import pytest
import torch

from _rars_inner_context import (
    CAP, MODES, Setting, classify_losses, continuous_losses, odds, partition, policies, query_dose, record, transfer,
)


@pytest.mark.parametrize("size", (4, 5, 9, 103, 1024, 12007))
def test_subcontext_conserves_real_rows(size: int) -> None:
    fit, hold = partition(size)
    assert np.all(np.diff(fit)>0) and np.all(np.diff(hold)>0)
    assert np.intersect1d(fit, hold).size == 0
    assert np.max(np.r_[fit, hold]) < size
    assert len(fit)+len(hold) == min(size, CAP)
    assert len(hold) == (min(size, CAP)+3)//4
    other = partition(size)
    np.testing.assert_array_equal(hold, other[1])


def test_uniform_loss_neutral_and_support_unchanged() -> None:
    blank = np.ones((4, 5))
    rules = policies(blank, blank, 15)
    z = torch.randn(26, 9)
    for option in rules.values():
        assert option.dose == pytest.approx(1.) and option.shift == pytest.approx(0.)
        a = query_dose(z, 15, option.dose)
        torch.testing.assert_close(a[:15], z[:15], atol=0, rtol=0)
    for strength in (0., .4, 1., 1.9):
        a = query_dose(z, 15, strength)
        torch.testing.assert_close(a[:15], z[:15], atol=0, rtol=0)
        torch.testing.assert_close(a[15:], strength*z[15:])


def test_decisions_are_not_grid_ensembles() -> None:
    loss = np.zeros((4, 5))
    loss[3, 4] = -1000.
    loss[0, 0] = -1000.
    spec = transfer(loss, 1.)
    assert spec["joint"] == Setting(2., 2.)
    assert spec["scale"] == Setting()
    assert spec["native"] == Setting(1., -2.)
    assert spec["written"].shift == pytest.approx(0.)
    shifted = transfer(7.+loss, 1.)
    assert shifted == spec
    x = np.array([0., .1, .7, 1.])
    assert odds(x, 0.) is x and odds(.6, 0.) == .6
    np.testing.assert_allclose(odds(odds(x, 1.), -1.), x)


def test_heldout_loss_units() -> None:
    rng = np.random.default_rng(87)
    x = rng.normal(size=(4, 5, 7, 4))
    y = rng.integers(4, size=7)
    p = np.exp(x)/np.exp(x).sum(3, keepdims=True)
    frozen = p.copy()
    loss, _ = classify_losses(np.log(p), y, np.ones(4))
    np.testing.assert_allclose(loss, -np.log(p[:, :, np.arange(7), y]).sum(2))
    np.testing.assert_array_equal(p, frozen)
    loss, _ = continuous_losses(x[..., 1], y, np.ones(7), 2.)
    np.testing.assert_allclose(loss, ((x[..., 1]-y)**2).sum(2)/5.)


def test_exclude_invalid_panels() -> None:
    with pytest.raises(ValueError):
        transfer(np.ones((3, 5)), .9)
    with pytest.raises(ValueError):
        record(12, np.arange(9), np.arange(3), {name: Setting() for name in MODES}, {}, [])
    with pytest.raises(ValueError):
        query_dose(torch.randn(3, 5), 3, 1.)
