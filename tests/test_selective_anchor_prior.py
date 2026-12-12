"""Verify representative frequencies separately from label ratios at the output."""

import pytest
import torch

from tabicl._model._anchor_prior import PriorMass


def test_class_mass_preserves_visible_histogram():
    y = torch.tensor([0., 1., 2., 0., 1., 0., 0., 2., 0., 3., 3.])
    ids = torch.tensor([0, 1, 2, 5, 7])
    probes = torch.tensor([9, 10])
    prior = PriorMass.fit(y, ids, probes, 4)
    assert prior.population == 9
    observed = torch.zeros(4).scatter_add_(0, y[ids].long(), prior.weights)
    torch.testing.assert_close(observed, torch.tensor([5., 2., 2., 0.]))
    assert prior.shift[0] > prior.shift[1] > prior.shift[2]
    y[probes] = 1
    updated = PriorMass.fit(y, ids, probes, 4)
    torch.testing.assert_close(prior.weights, updated.weights)
    torch.testing.assert_close(prior.shift, updated.shift)
    assert torch.isfinite(updated.prior).all()
    with pytest.raises(ValueError, match="visible class"):
        PriorMass.fit(y, ids[:2], probes, 4)
