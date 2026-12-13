"""A800: python -m pytest tests/test_selective_adaptive_keys.py."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_adaptive_keys import AdaptiveKeys, _address, _likelihood, MASS, KINDS
from _selective_key_memory import KeyMemory
from study_selective_adaptive_keys import _scores


def _sample() -> tuple:
    g = torch.Generator().manual_seed(69)
    x = torch.randint(4, (1024, 11), generator=g).float()
    y = (x[:, 0] + x[:, 1]).long() % 3
    return x, y


def test_literal_loo_estimate() -> None:
    labels = torch.tensor([0, 1, 1, 2, 2, 2, 0])
    code = torch.tensor([[1, 1, 1, 7, 7, 8, 9], [7, 4, 4, 4, 2, 2, 1]])
    scores, alphas = _likelihood(code, F.one_hot(labels).float())
    for i, pattern in enumerate(code):
        rows = []
        for a in MASS:
            probs = []
            for j in range(len(labels)):
                keep = torch.arange(len(labels)) != j
                base = (1. + (labels[keep] == labels[j]).sum()) / (len(labels) + 2)
                pool = labels[(pattern == pattern[j]) & keep]
                prob = ((pool == labels[j]).sum() + a * base) / (len(pool) + a)
                probs.append((prob / base).log())
            rows.append(torch.stack(probs).mean())
        torch.testing.assert_close(scores[i], max(rows))
        assert alphas[i] == MASS[torch.stack(rows).argmax()]


@pytest.mark.parametrize("kind", KINDS)
def test_dictionary_budget_and_unseen_cells(kind: str) -> None:
    x, y = _sample()
    index = AdaptiveKeys.fit(x, y, 3, kind)
    assert index.width == 21 and len(index.tensors()) == 8
    assert torch.all(index.counts.sum((1, 2)) == len(x))
    assert index.read(x[:3] - 30).abs().max() == 0.
    torch.testing.assert_close(index.read(x[:7]), index.read(x)[:7])
    if kind == "sharp":
        fixed = KeyMemory.fit(x, y, 3)
        torch.testing.assert_close(fixed.read(x), replace(index, strength=index.strength * 0 + 16.).read(x))


def test_smaller_width_preserves_finite_predictions() -> None:
    x, y = _sample()
    for d in (1, 2):
        item = AdaptiveKeys.fit(x[:, :d], y, 3, "third")
        assert item.width == d * (d + 1) // 2
        assert torch.isfinite(item.read(x[:, :d])).all()


def test_holdout_label_changes_do_not_feed_back() -> None:
    x, y = _sample()
    args = (x[:600], y[:600], 3, 162, x[600:950])
    b = y[600:950].clone()
    first = _scores(*args, b, x[950:], 0)
    held = first["pair"].fold_order.tensor_split(2)[0]
    b[held] = (b[held] + 1) % 3
    other = _scores(*args, b, x[950:], 0)
    for name in first:
        torch.testing.assert_close(first[name].scores[held], other[name].scores[held])


def test_detect_overflow() -> None:
    with pytest.raises(ValueError):
        _address(torch.zeros(2, 7), torch.zeros(1, 3), 4_000_000)
