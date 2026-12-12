"""No calibration or production rows enter the greedy address search."""

import pytest
import torch

from tabicl._model._anchor_branches import BranchMemory, _address, _predictive_gain


def test_scores_use_the_other_half():
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    code = torch.stack((y, torch.zeros_like(y), torch.cat((y[:4], 1 - y[4:]))))[None]
    metrics = _predictive_gain(code, y, torch.tensor([.5, .5]), 2, 2.)
    torch.testing.assert_close(metrics, torch.tensor([[.75, .50, .25]]).log())


@pytest.mark.parametrize("guided", [True, False])
def test_full_u_votes_and_independent_predictions(guided):
    torch.manual_seed(123)
    x, y = torch.randn(520, 4), torch.randint(3, (520,))
    x[:, 0] = y
    levels = (1, 3, 5)
    model = BranchMemory.fit(x, y, 3, 31, 10, levels, 24, 113, guided)
    mixed = BranchMemory.fit(x, y, 3, 31, 10, levels, 24, 113, guided, True)
    torch.testing.assert_close(model.columns, mixed.columns)
    torch.testing.assert_close(model.cuts, mixed.cuts)
    assert not torch.equal(model.tables[-1], mixed.tables[-1])
    prior = (y.bincount() + 1.) / (len(y) + 3)
    code = _address(x, model.columns[:3], model.cuts[:3])
    values = []
    for row in code:
        label = torch.bincount(row * 3 + y, minlength=24).view(8, 3)
        exact = (label + 8. * prior).log() - prior.log()
        values.append(exact - exact.mean(1, keepdim=True))
    torch.testing.assert_close(model.tables[1], torch.stack(values))
    test = torch.randn(101, 4)
    first = model.retrieve(test)
    assert first.shape == (101, 3, 3)
    torch.testing.assert_close(first[5:10], model.retrieve(test[5:10]))
    if guided:
        assert (model.retrieve(x)[..., -1].argmax(1) == y).float().mean() > .95


def test_workspace_bound():
    with pytest.raises(ValueError):
        BranchMemory.fit(torch.randn(128, 1), torch.zeros(128), 3, 7, 512, (10, 12, 15))
