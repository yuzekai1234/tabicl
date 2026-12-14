"""A800: python -m pytest tests/test_selective_sorted_memory.py."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_sorted_memory import SortedMemory, SortedPrior, WIDTHS, _counts


def _data(d: int = 8) -> tuple:
    g = torch.Generator().manual_seed(1302)
    x = torch.randint(20, (893, d), generator=g).float()
    y = torch.randint(3, (len(x),), generator=g).float()
    return x[:503], y[:503], x[503:780], y[503:780], x[780:]


@pytest.mark.parametrize("d", [1, 3, 7])
def test_windows_preserve_all_ties(d: int) -> None:
    x, y, _, _, q = _data(d)
    q = torch.cat([q[:3], q[:1] - 100, q[:1] + 100])
    bank = SortedMemory.fit(x, y, 3, 11, moments=False, keys=False)
    count = _counts(bank.values, bank.prefix, q[:, bank.axes].T.contiguous())
    for j, col in enumerate(bank.axes.tolist()):
        values = bank.values[j].tolist()
        for t, item in enumerate(q[:, col]):
            low = sum(v < float(item) for v in values)
            high = sum(v <= float(item) for v in values)
            for i, width in enumerate(WIDTHS):
                start = min(len(x) - width, max(0, (low + high - width) // 2))
                left = values[min(start, low)]
                right = values[max(start + width, high) - 1]
                ids = (x[:, col] >= left) & (x[:, col] <= right)
                actual = torch.bincount(y[ids].long(), minlength=3).float()
                torch.testing.assert_close(count[j * len(WIDTHS) + i, t], actual)


def test_partial_fit_and_prefix_reuse() -> None:
    x, y, a, b, q = _data()
    bank = SortedMemory.fit(x, y, 3, 151)
    short = replace(bank, evidence=replace(bank.evidence, exact=None))
    terms = bank.read(a)
    torch.testing.assert_close(short.read(a), terms[:, :, :short.width])
    prior = SortedPrior.fit(short, a, b, 151, terms=terms[:, :, :short.width].contiguous())
    want = SortedPrior.fit(short, a, b, 151)
    torch.testing.assert_close(prior.read(q), want.read(q))
    torch.testing.assert_close(prior.read(q[:1]), prior.read(q)[:1], rtol=1.e-4, atol=1.e-4)
    torch.testing.assert_close(prior.read(torch.cat([a, q]), len(a)), torch.cat([prior.active, prior.read(q)]))
    assert all(isinstance(value, torch.Tensor) for value in prior.tensors())


def test_masked_labels_and_channel_order() -> None:
    x, y, a, b, q = _data(3)
    bank = SortedMemory.fit(x, y, 3, 151)
    first = SortedPrior.fit(bank, a, b, 151)
    ids = first.order.tensor_split(2)[0]
    b[ids] = (b[ids] + 1.) % 3
    second = SortedPrior.fit(bank, a, b, 151)
    torch.testing.assert_close(first.active[ids], second.active[ids])
    assert not torch.allclose(first.read(q), second.read(q))
    with pytest.raises(ValueError):
        second.read(q, 17)
    with pytest.raises(ValueError):
        SortedMemory.fit(x, y, 3, 151, moments=False, keys=True)
