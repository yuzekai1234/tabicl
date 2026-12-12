"""A800: python -m pytest tests/test_selective_key_memory.py."""

from itertools import combinations
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_key_memory import KeyMemory, PSEUDO, _messages, _screen
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldPrior


def _sample(d: int = 9, n: int = 64) -> tuple:
    rng = torch.Generator().manual_seed(228)
    x = torch.randint(9, (n, d), generator=rng).float()
    y = torch.randint(3, (n,), generator=rng)
    return x, y


@pytest.mark.parametrize("d", [1, 3, 9])
def test_directly_count_keys_and_unknowns(d: int) -> None:
    x, y = _sample(d)
    memory = KeyMemory.fit(x, y, 3)
    columns = memory.columns.tolist()
    expected_groups = [[v] for v in columns] + [list(t) for t in combinations(columns, 2)]
    query = torch.cat((x[:12], x[:2] + 1.e-3, x[:2] + 100))
    actual = memory.read(query)
    assert actual[-4:].count_nonzero() == 0
    prior = (torch.bincount(y, minlength=3) + 1.) / (len(y) + 3)
    for i, row in enumerate(query):
        for j, g in enumerate(expected_groups):
            counts = torch.bincount(y[(x[:, g] == row[g]).all(1)], minlength=3)
            expected = torch.log1p(counts / (PSEUDO * prior))
            torch.testing.assert_close(actual[i, :, j], expected - expected.mean())
    torch.testing.assert_close(actual[:12], memory.read(x[:12]))


def test_support_only_screen_matches_refits() -> None:
    x, y = _sample()
    hot = F.one_hot(y, 3).float()
    actual = _screen(x, hot)
    gains = []
    for i in range(len(x)):
        rest = torch.arange(len(x)) != i
        prior = (hot[rest].sum(0) + 1.) / (len(y) + 2)
        selected = x[rest] == x[i]
        own = (selected * (y[rest] == y[i])[:, None]).sum(0)
        p = (own + PSEUDO * prior[y[i]]) / (selected.sum(0) + PSEUDO)
        gains.append((p / prior[y[i]]).log())
    torch.testing.assert_close(actual, torch.stack(gains).mean(0))


def test_recoding_category_values_is_invariant() -> None:
    x, y = _sample()
    mapping = torch.tensor([63., -9., 150., .3, 0., -43., 66., 73., 6.])
    first = KeyMemory.fit(x, y, 3)
    z = mapping[x.long()]
    other = KeyMemory.fit(z, y, 3)
    torch.testing.assert_close(first.columns, other.columns)
    torch.testing.assert_close(first.read(x), other.read(z))


def test_recomputed_controls_and_fold_isolation() -> None:
    x, y = _sample(6, 380)
    q, a = x[-10:], x[300:370]
    x0, y0, b = x[:300], y[:300].float(), y[300:370].float()
    geometry = FoldGeometry.fit(x0, y0, 3, 42, "none", 0, False)
    memory = KeyMemory.fit(x0, y0, 3)
    widths = dict(base=0, all=len(memory.keys))
    bank = FoldBank.build(geometry, a, b)
    messages = _messages(bank, memory, q, widths)
    prior = FoldPrior.fit(x0, y0, 3, 42, "none", 0, (a, b))
    k = len(a)
    expected = prior.read(torch.cat((a, q)), k)
    torch.testing.assert_close(messages["base"].scores, expected)
    held = prior.order.tensor_split(2)[0]
    changed = b.clone()
    changed[held] = (changed[held] + 1) % 3
    rep = _messages(FoldBank.build(geometry, a, changed), memory, q, widths)
    torch.testing.assert_close(rep["all"].scores[held], messages["all"].scores[held])


@pytest.mark.parametrize("bad", [0, 7])
def test_invalid_axis_budget(bad: int) -> None:
    x, y = _sample()
    with pytest.raises(ValueError):
        KeyMemory.fit(x, y, 3, axes=bad)
