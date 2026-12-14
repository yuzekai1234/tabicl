"""A800: python -m pytest tests/test_selective_curve.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_curve import CurveIndex, CurveMemory, _morton, _candidates, _axes, SCALES
from _selective_sorted_memory import SortedMemory, SortedPrior


def _data(d: int, n: int = 530) -> tuple:
    g = torch.Generator().manual_seed(9)
    x = torch.randint(41, (n, d), generator=g).float()
    y = torch.randint(3, (n,), generator=g)
    return x, y


@pytest.mark.parametrize("d", [1, 2, 6, 18])
def test_route_limits_and_repeated_keys(d: int) -> None:
    x, y = _data(d)
    x[450:] = x[5]
    a = torch.arange(min(d, 3))
    routes = _axes(torch.ones(2 * d), a)
    assert all(len(row.unique()) == len(row) for row in routes)
    fitted = CurveIndex.fit(x, y, 3, a, 9, 1)
    assert len(fitted.votes) == len(x.unique(dim=0))
    z = fitted.mapping.apply(x[:11])
    order = _morton(z[:, d:], fitted.axes)
    ids, valid = _candidates(fitted.code, fitted.order, order)
    assert ids.shape[1] <= 128
    assert all(len(r.unique()) == v.sum() for r, v in zip(ids, valid))
    result = fitted.read(x[:11])
    torch.testing.assert_close(result[:1], fitted.read(x[:1]))
    assert torch.isfinite(result).all() and result.shape == (11, 3, len(SCALES))


def test_all_tied_inputs_include_the_complete_distribution() -> None:
    x, y = _data(4)
    x.zero_()
    fitted = CurveIndex.fit(x, y, 3, torch.arange(3), 9, 0)
    assert len(fitted.bank) == 1
    p = y.bincount(minlength=3).float() / len(y)
    base = (p + 1. / 3).log()
    torch.testing.assert_close(fitted.read(x[:1])[0], (base - base.mean())[:, None].expand(-1, 4))


def test_oracle_when_all_distinct_keys_fit_and_held_labels_are_hidden() -> None:
    x, y = _data(7)
    x[:300] = x[torch.arange(300) % 25]
    base = SortedMemory.fit(x[:300], y[:300], 3, 24)
    idx = CurveIndex.fit(x[:300], y[:300], 3, base.axes, 24, 2)
    m = CurveMemory(base, idx)
    z = idx.mapping.apply(x[300:310])
    scale, factor = idx.scale
    dist = ((((z - idx.mean) / scale).clamp(-6, 6) * factor)[:, None] - idx.bank).square().sum(2)
    votes = idx.votes[dist.argsort(dim=1, stable=True)]
    expect = torch.stack([(votes[:, :s].sum(1) + 1. / 3).log() for s in SCALES], 2)
    torch.testing.assert_close(idx.read(x[300:310]), expect - expect.mean(1, keepdim=True))
    assert m.width == base.width + len(SCALES)
    first = SortedPrior.fit(m, x[300:], y[300:], 72)
    held = first.order.tensor_split(2)[1]
    y[300 + held] = (y[300 + held] + 1) % 3
    second = SortedPrior.fit(m, x[300:], y[300:], 72)
    torch.testing.assert_close(first.active[held], second.active[held])
    assert len(first.tensors()) == len(base.tensors()) + len(idx.tensors()) + 5


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        _axes(torch.ones(5), torch.tensor([0]))
    x, y = _data(2, 50)
    with pytest.raises(ValueError):
        CurveIndex.fit(x, y, 3, torch.arange(2), 1)
