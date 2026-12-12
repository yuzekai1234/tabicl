"""Support-only column orderings and supervised query retrieval (A800 tests)."""

import pytest
import torch

from tabicl._model._rank_memory import RankMemory, _bounds, _local_counts, _probe_skill, _rank


def test_insertion_ranks_and_boundary_ties():
    ordered = torch.tensor([[1.0, 2, 2, 2, 3, 4, 4]])
    q = torch.tensor([[0.0], [1.0], [2.0], [2.5], [4.0], [6.0]])
    left, right = _bounds(ordered, q)
    prefix = torch.arange(8)[None, :, None].float()
    counts, total = _local_counts(ordered, prefix, left, right, 2)
    torch.testing.assert_close(total, torch.tensor([[4, 4, 3, 4, 2, 2]]))
    torch.testing.assert_close(counts[:, :, 0], total.float())
    expected = torch.tensor([0, 1, 5, 8, 12, 14]) / 7 - 1
    torch.testing.assert_close(_rank(ordered, q)[:, 0], 3**0.5 * expected)


@pytest.mark.parametrize("mode", ["guided", "guided_raw", "rank"])
def test_calibration_ignores_queries_and_label_order(mode):
    torch.manual_seed(122)
    x = torch.randn(729, 7)
    x[:, -1] = 0
    y = (x[:, 0] > 0).long()
    q = torch.randn(19, x.size(1))
    mem = RankMemory.fit(x, y, 2, 184, mode)
    assert mem.bank.keys.size(1) == len(y)
    if mode != "rank":
        assert mem.skill[0] > 0.5
        assert mem.skill[1:].max() < 0.1
    flip = RankMemory.fit(x, 1 - y, 2, 184, mode)
    torch.testing.assert_close(flip.skill, mem.skill)
    a = mem.lookup(q).complete
    torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
    torch.testing.assert_close(a[3:8], mem.lookup(q[3:8]).complete)
    torch.testing.assert_close(a, flip.lookup(q).complete.flip(-1))
    if mode != "guided_raw":
        remapped = RankMemory.fit(x.exp(), y, 2, 184, mode)
        torch.testing.assert_close(a, remapped.lookup(q.exp()).complete)


def test_zero_skill_fallback_and_tiny_table():
    x = torch.ones(100, 4)
    y = torch.arange(100) % 3
    assert not _probe_skill(x, y, 3, 0).any()
    a = RankMemory.fit(x, y, 3, 0, "guided").lookup(x[:3]).complete
    b = RankMemory.fit(x, y, 3, 0, "rank").lookup(x[:3]).complete
    torch.testing.assert_close(a, b)
    assert a.isfinite().all()
    with pytest.raises(ValueError):
        RankMemory.fit(x, y[:-1], 3, 0, "guided")
