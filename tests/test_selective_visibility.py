"""Validate the support accounting of unrepresented evidence."""

import pytest
import torch

from tabicl._model._routed_evidence import Visibility


def test_vote_mass_and_visibility():
    y = torch.tensor([0, 1, 1, 0, 1])
    active = torch.tensor([[0, 3], [1, 2]])
    near = torch.tensor([[0, 1, 4, 2], [4, 3, 2, 0]])
    mass = torch.tensor([[.75, .25], [1., 0.]])
    v = Visibility.from_neighbors(near, y, 2, active, mass, power=0.)
    torch.testing.assert_close(v.full, torch.tensor([[.25, .75], [.5, .5]]))
    torch.testing.assert_close(v.kept, torch.tensor([[.25, .5], [.5, .25]]))
    torch.testing.assert_close(v.visible, torch.tensor([[.1875, .125], [.5, 0.]]))
    single = Visibility.from_neighbors(near[1:], y, 2, active, mass[1:], power=0.)
    torch.testing.assert_close(single.visible, v.visible[1:])


@pytest.mark.parametrize("rule", ["omitted", "dropped_log", "unseen", "unseen_log"])
def test_full_exposure_is_identity(rule):
    y = torch.tensor([0, 0, 1, 1, 2, 0])
    full = torch.arange(6)[None]
    near = torch.tensor([[1, 3], [2, 4], [1, 5]])
    mass = torch.ones(3, 1)
    votes = Visibility.from_neighbors(near, y, 3, full, mass)
    scores = torch.tensor([[2., 1., -1.], [-120., 0., 0.], [3., 1., -5.]])
    torch.testing.assert_close(votes.correction(scores, rule, 1.), scores)
    with pytest.raises(ValueError):
        votes.correction(scores, "bad", 1.)


@pytest.mark.parametrize("rule", ["pool", "add", "log", "omitted", "dropped_log", "unseen", "unseen_log"])
def test_shift_invariance_and_zero_correction(rule):
    y = torch.tensor([0, 0, 1])
    votes = Visibility.from_neighbors(torch.tensor([[1, 2]]), y, 2, torch.tensor([[0], [1]]), torch.tensor([[.2, .8]]))
    scores = torch.tensor([[.25, -.25]])
    torch.testing.assert_close(votes.correction(scores, rule, 0.), scores)
    p = votes.correction(scores, rule, .2).softmax(1)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p, votes.correction(scores - 5, rule, .2).softmax(1))
