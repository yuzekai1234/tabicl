"""Compare expected counts with disjoint rows and exact tie permutations."""

import itertools

import pytest
import torch

from tabicl._model._anchor_calibration import _basis, neighborhood_terms
from tabicl._model._anchor_ties import TiedRows


def test_duplicate_means_match_exhaustive_rank_permutations():
    x = torch.tensor([[.0], [1.], [-.0], [.0], [2.], [2.]])
    y = torch.tensor([0, 1, 1, 2, 1, 0])
    active = torch.tensor([True, False, True, False, True, False])
    bank = TiedRows.build(x, y, 3, active, 7)
    torch.testing.assert_close(x[bank.representative], torch.arange(3.)[:, None])
    torch.testing.assert_close(bank.mass, torch.tensor([3., 1., 2.]))
    z = torch.tensor([[1., .7, .5]])
    unique = torch.tensor([[0, 1, 2]])
    near = torch.tensor([[3, 0, 2, 1, 5, 4]])
    scales = (1, 2, 3, 4, 5, 6, 64)
    ordinary = bank.terms(z, near, "marginal", scales)
    expanded = bank.terms(z, unique, "expand", scales)
    expected = {}
    permutations = torch.tensor([a + (1,) + b for a in itertools.permutations([0, 2, 3])
                                 for b in itertools.permutations([4, 5])])
    for size in scales:
        rows = permutations[:, :size]
        label = torch.nn.functional.one_hot(y[rows], 3).float()
        full = label.sum(1).mean(0, keepdim=True)
        selected = (label * active[rows][..., None]).sum(1).mean(0, keepdim=True)
        expected.update(_basis(z, full, selected, size))
    torch.testing.assert_close(ordinary, expected)
    torch.testing.assert_close(expanded, expected)
    other = bank.terms(z, near[:, [1, 2, 0, 3, 5, 4]], "marginal", scales)
    torch.testing.assert_close(other, expected)


@pytest.mark.parametrize("mode", ["unique", "expand", "marginal"])
def test_no_duplicate_is_identity(mode):
    torch.manual_seed(22)
    x = torch.randn(109, 6)
    y = torch.randint(0, 4, (109,))
    active = torch.rand(109) < .25
    ids = torch.nonzero(active).flatten()
    bank = TiedRows.build(x, y, 4, active, 71)
    z = torch.randn(32, 4)
    near = torch.rand((32, 109)).argsort(1)[:, :64]
    expected = neighborhood_terms(z, y, ids, near)
    torch.testing.assert_close(bank.terms(z, near, mode), expected)
    with pytest.raises(ValueError):
        bank.terms(z[:10], near)
