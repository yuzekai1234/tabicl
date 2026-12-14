"""Check residual address search, full leaf updates and independent query semantics."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_boost import ResidualTables, _split


def test_search_matches_exhaustive_gain():
    rng = torch.Generator().manual_seed(71)
    z = torch.randint(5, (7, 256), generator=rng)
    ids = torch.randint(2, (256,), generator=rng)
    terms = torch.cat((torch.randn(3, 256, generator=rng), torch.rand(3, 256, generator=rng)))
    axis, cut = _split(z, ids, terms, 2, 5, 3.)

    def score(indices):
        g, h = terms[:, indices].sum(1).chunk(2)
        return (g.square() / (h + 3.)).sum().item()

    for i in range(2):
        all_tests = [(score((z[d] <= b) & (ids == i)) + score((z[d] > b) & (ids == i)), d, b)
                     for d in range(7) for b in range(4)]
        _, d, b = max(all_tests)
        assert (axis[i], cut[i]) == (d, b)


def test_exact_leaf_correction_includes_non_sampled_rows():
    x = torch.arange(120.).reshape(-1, 1)
    y = (x[:, 0] > 69).long()
    model = ResidualTables.fit(x, y, 2, 45, (1,), depth=1, bins=6, sample=23)
    scores = model.retrieve(x).squeeze(-1)
    chosen = model.cuts[0, model.thresholds[0, 0]]
    for ix in (x[:, 0] <= chosen, x[:, 0] > chosen):
        p = model.bias.softmax(0)
        grad = (F.one_hot(y[ix], 2) - p).sum(0)
        hess = ix.sum() * p * (1 - p)
        delta = (grad / (hess + 3.)).clamp(-4., 4.)
        value = model.bias + .175 * (delta - delta.mean())
        torch.testing.assert_close(scores[ix], value.expand_as(scores[ix]))


@pytest.mark.parametrize("classes", [2, 4])
def test_disjoint_signal_and_batch_independence(classes):
    torch.manual_seed(113)
    x = torch.randn(2301, 9)
    x[:, 3] = 1.
    y = torch.bucketize(x[:, 0].contiguous(), torch.linspace(-1., 1., classes + 1)[1:-1])
    args = dict(classes=classes, seed=83, stages=(1, 4, 12), depth=4, candidates=7, sample=1024)
    model = ResidualTables.fit(x[:2048], y[:2048], **args)
    corrupt = ResidualTables.fit(x[:2048], y[:2048], **args, shuffle=True)
    target = x[2048:]
    values = model.retrieve(target)
    assert values.shape == (253, classes, 3)
    torch.testing.assert_close(model.retrieve(target[[5, 0]]), values[[5, 0]])
    real = F.cross_entropy(values[..., -1], y[2048:])
    bad = F.cross_entropy(corrupt.retrieve(target)[..., -1], y[2048:])
    assert real < bad * .6
    for invalid in ({"depth": 0}, {"stages": (10, 2)}, {"rate": 0.}, {"bins": 1}):
        with pytest.raises(ValueError):
            ResidualTables.fit(x, y, **(args | invalid))
