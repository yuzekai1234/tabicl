"""A tied rank address must not distinguish two active labels at that address."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_index import WindowIndex


@pytest.mark.parametrize("columns", [(0,), (0, 1)])
def test_fixed_tie_mask(monkeypatch, columns):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_tied_address import excluded, within_key

    x = torch.tensor([[0., 1.], [0., 1.], [0., 2.], [1., 1.], [2., 0.], [0., 1.], [1., 1.]])
    y = torch.tensor([0, 1, 0, 2, 0, 2, 1])
    k = 4
    target = torch.cat((x[:k], x[:1], torch.tensor([[0., .5], [0., 3.], [5., 0.], [-1., -1.]])))
    bank = WindowIndex.build(x, y, 3, columns)
    single, masked, keys, size = excluded(bank, target, y[:k])
    assert (size[:2] == (3 if len(columns) == 1 else 2)).all()
    assert torch.equal(masked[0], masked[1]) and torch.equal(masked[0], masked[k])
    assert (single[0, 0] < single[1, 0]).all()
    perm = within_key(keys, 17)
    assert torch.equal(keys, keys[perm]) and torch.equal(perm.sort().values, torch.arange(k))
    torch.testing.assert_close(single[k:], bank.logits(target[k:]))
    assert torch.isfinite(masked).all()
    # Alter every active label at this address. No held-out label may enter its readout.
    altered = y.clone()
    altered[:k][keys == keys[0]] = 2
    changed = WindowIndex.build(x, altered, 3, columns)
    _, other, _, _ = excluded(changed, target, altered[:k])
    torch.testing.assert_close(other[[0, 1, k]], masked[[0, 1, k]])


@pytest.mark.parametrize("classes", [2, 3, 10])
def test_tie_mask_consistency(monkeypatch, classes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_tied_address import excluded

    rng = torch.Generator().manual_seed(17)
    x = torch.randint(5, (600, 4), generator=rng).float()
    y = torch.randint(classes, (600,), generator=rng)
    bank = WindowIndex.build(x, y, classes, (2, 1))
    values = excluded(bank, x[:400], y[:260])
    reverse = excluded(bank, torch.cat((x[:260].flip(0), x[260:340])), y[:260].flip(0))
    for a, b in zip(values, reverse):
        torch.testing.assert_close(a[:260], b[:260].flip(0))
        torch.testing.assert_close(a[260:340], b[260:])
