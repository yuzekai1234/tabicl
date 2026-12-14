"""A800: python -m pytest tests/test_selective_contrasts.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_contrasts import Histogram, _cuts, _directions, _gains, PRIOR


def test_precision_residual_equals_column_regression() -> None:
    torch.manual_seed(100)
    x = torch.randn(403, 5)
    x[:, 2] = .98 * x[:, 1] + .02 * x[:, 2]
    reg = .02
    mu, s, dirs = _directions(x, reg)
    z = (x - mu) / s
    for j in range(5):
        sub = z[:, torch.arange(5) != j]
        rho = reg * len(x) * torch.eye(4, dtype=z.dtype)
        beta = torch.linalg.solve(sub.T @ sub + rho, sub.T @ z[:, j])
        torch.testing.assert_close(z @ dirs[:, j], z[:, j] - sub @ beta)


def test_leave_one_out_screen() -> None:
    torch.manual_seed(201)
    x = torch.randint(12, (501, 3)).float()
    y = torch.randint(3, (501,))
    value = _gains(x, y, 3)
    cells = torch.searchsorted(_cuts(x.T, 64), x.T.contiguous())
    for j in range(3):
        scores = []
        for i in range(len(y)):
            group = (cells[j] == cells[j, i]) & (torch.arange(len(y)) != i)
            prior = (y == y[i]).sum() / (len(y) - 1 + 3)
            p = ((y[group] == y[i]).sum() + PRIOR * prior) / (group.sum() + PRIOR)
            scores.append(p.log() - prior.log())
        torch.testing.assert_close(value[j], torch.stack(scores).mean())


@pytest.mark.parametrize("kind", ["original", "conditional", "mixed"])
def test_duplicate_lookup_rare_missing_class_and_storage(kind: str) -> None:
    torch.manual_seed(202)
    x = torch.randint(32, (800, 5)).float()
    x[:, 2], x[:, 4] = x[:, 1].clone(), 2.
    y = torch.randint(3, (800,))
    h = Histogram.fit(x, y, 4, 19, kind)
    q = torch.cat((x, x[:30]))
    z = h.read(q)
    assert z.shape == (830, 4, 12)
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z[:30], h.read(x[:30]), rtol=0., atol=0.)
    torch.testing.assert_close(z[:30], z[-30:])
    torch.testing.assert_close(z.sum(1), torch.zeros(830, 12), atol=2.e-6, rtol=0.)
    other = Histogram.fit(x.repeat(2, 1), y.repeat(2), 4, 19, kind)
    assert sum(t.nbytes for t in other.tensors()) == sum(t.nbytes for t in h.tensors())


def test_sparse_conditional_feature_separates_oblique_target() -> None:
    torch.manual_seed(2001)
    x = torch.randn(9000, 3)
    x[:, 1] = x[:, 0] + .01 * x[:, 1]
    y = (x[:, 0] > x[:, 1]).long()
    record = Histogram.fit(x, y, 2, 82, "conditional")
    base = Histogram.fit(x, y, 2, 82, "original")
    assert record.gains.max() > .5 and base.gains.max() < .02
    with pytest.raises(ValueError):
        record.read(x[:, :2])
