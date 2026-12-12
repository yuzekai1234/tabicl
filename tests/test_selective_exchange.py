"""Check distinct support coverage, replicated routing and strict K per view."""

import pytest
import torch

from tabicl._model._balanced_context import assignment, exchange_rows
from tabicl._model._regions import Regions


@pytest.mark.parametrize("n,k", [(103, 1), (100, 24), (100, 25), (105, 27), (200, 90), (149, 148), (90, 90)])
@pytest.mark.parametrize("reserve", [0., 0.125, 0.5])
def test_exchange_never_wastes_a_slot_until_full_coverage(n, k, reserve):
    gen = torch.Generator().manual_seed(71)
    x = torch.randn(n, 4, generator=gen)
    y = torch.arange(n) % 3
    layout = Regions.fit(x, y, 3, 4, 4, 42, learned=False)
    selected = exchange_rows(layout, k, reserve)
    assert selected.shape == (4, k)
    assert len(selected.unique()) == min(n, 4 * k)
    assert all(len(r.unique()) == k for r in selected)
    other = Regions.fit(x, (y + 1) % 3, 3, 4, 4, 42, learned=False)
    assert torch.equal(selected, exchange_rows(other, k, reserve))
    members = assignment(layout, selected)
    torch.testing.assert_close(members.sum(1), torch.ones(n))
    for j, ids in enumerate(selected):
        assert torch.all(members[ids, j] > 0)
        assert int((layout.owner[ids] != j).sum()) >= min(int(k * reserve), int((layout.owner != j).sum()))
    weights = layout.weights(x[:6], membership=members)
    torch.testing.assert_close(weights.sum(1), torch.ones(6))
    torch.testing.assert_close(layout.weights(x[4:5], membership=members), weights[4:5])


def test_ungathered_rows_vote_for_their_original_region():
    x = torch.randn(64, 5)
    y = torch.arange(64) % 2
    layout = Regions.fit(x, y, 2, 2, 4, 719, learned=False)
    selected = layout.select(4)
    members = assignment(layout, selected)
    mask = torch.ones(len(x), dtype=torch.bool)
    mask[selected] = False
    base = torch.nn.functional.one_hot(layout.owner, 2).float().repeat(1, 2) / 2
    torch.testing.assert_close(members[mask], base[mask])
    with pytest.raises(ValueError):
        exchange_rows(layout, 4)
    with pytest.raises(ValueError):
        assignment(layout, selected[:2])
    with pytest.raises(ValueError):
        layout.weights(x[:1], membership=members[:, :2])
