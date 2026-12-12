"""Check one-bank active reads against physically deleting the row."""

from dataclasses import replace

import pytest
import torch

from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_exclusion import exclude_labels, rank_without_self
from tabicl._model._anchor_index import WindowIndex
from tabicl._model._anchor_order import ConditionalOrder


@pytest.mark.parametrize("cols", [(0,), (0, 1)])
@pytest.mark.parametrize("n", [2, 7, 37, 161])
def test_rank_virtual_deletion_with_ties(cols, n):
    gen = torch.Generator().manual_seed(717)
    x = torch.randn(n, 2, generator=gen).round()
    y = torch.randint(3, (n,), generator=gen)
    hot = torch.nn.functional.one_hot(y, 3).float()
    model = WindowIndex.build(x, y, 3, cols)
    scores = rank_without_self(model, x, hot)
    for j in torch.arange(n):
        keep = torch.arange(n) != j
        one = WindowIndex.build(x[keep], y[keep], 3, cols)
        torch.testing.assert_close(scores[j], one.logits(x[j:j + 1])[0])


@pytest.mark.parametrize("inverted", [0, 1])
@pytest.mark.parametrize("duplicate", [False, True])
def test_remove_one_row_without_changing_metric(inverted, duplicate):
    gen = torch.Generator().manual_seed(273)
    x = torch.randn(297, 9, generator=gen)
    x[:, :2] = x[:, :2].round()
    y = torch.randint(4, (len(x),), generator=gen)
    if duplicate:
        x[:12] = x[0].clone()
        x[-1] = x[9]
    empty = torch.empty(0, dtype=torch.long)
    ids = torch.tensor([0, 1, 9, 34, 172, 296])
    metric = RetrievalCalibration.fit(x, y, 4, empty, ids, 91, 0, False)
    axes = ConditionalOrder(0, 1, 0., 0.)

    def make(mask):
        local = replace(metric, x=x[mask], y=y[mask])
        return DistinctIndex.build(local, axes, "unique", 91, False, inverted)

    book = make(torch.arange(len(x)))
    terms = exclude_labels(book, ids, y[ids], torch.bincount(y, minlength=4))
    for i, j in enumerate(ids):
        keep = torch.arange(len(x)) != j
        ref = make(keep)
        bias = _center((torch.bincount(y[keep], minlength=4) + 1.).log())
        read = ref.terms(x[j:j + 1], bias[None])
        for name, value in terms.items():
            torch.testing.assert_close(value[i], read[name][0])


def test_repeated_single_key_is_well_defined():
    x = torch.zeros(100, 2)
    y = torch.arange(len(x)) % 2
    ids = torch.tensor([0, 3, 17])
    metric = RetrievalCalibration.fit(x, y, 2, ids[:0], ids, 91, 0, False)
    index = DistinctIndex.build(metric, ConditionalOrder(0, 1, 0., 0.), "unique", 91, False, 1)
    data = exclude_labels(index, ids, y[ids], torch.bincount(y))
    assert all(torch.isfinite(value).all() for value in data.values())
    torch.testing.assert_close(data["pool1"], data["pool64"])
    assert data["pool1"][0, 0] < 0 < data["pool1"][1, 0]
