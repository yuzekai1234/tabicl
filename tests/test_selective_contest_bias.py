"""Partly guided selection changes row IDs, never class quotas."""

import pytest
import torch

from tabicl._model._support_value import _contest


@pytest.mark.parametrize("size", [4, 18, 55, 98, 125])
def test_priority_randomizes_whole_contests(size):
    y = torch.arange(128) % 5
    score = torch.linspace(0., 1., len(y))
    picked = torch.arange(size)
    base = _contest(y, picked, torch.zeros_like(score), 42)
    assert torch.equal(_contest(y, picked, score, 42, priority=0.), base)
    assert torch.equal(_contest(y, picked, score, 42, priority=1.), _contest(y, picked, score, 42))
    for p in (0., .25, .5, .75, 1.):
        chosen = _contest(y, picked, score, 42, priority=p)
        assert len(chosen) == size and len(chosen.unique()) == size
        assert torch.equal(torch.bincount(y[chosen]), torch.bincount(y[picked]))
    with pytest.raises(ValueError):
        _contest(y, picked, score, 42, priority=-.01)
