"""Check the exact ridge identity, its own-label invariance and test isolation."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _selective_press import features, leave_one_out


@pytest.mark.parametrize("width", [3, 31])
def test_analytic_vs_explicit_refits(width: int) -> None:
    g = torch.Generator().manual_seed(142)
    x = torch.randn(25, width, dtype=torch.double, generator=g)
    y = torch.randn(18, 4, dtype=torch.double, generator=g)
    y[3] *= 4
    expected = []
    for i in range(len(x)):
        keep = torch.arange(len(y)) != i
        z, t = x[:len(y)][keep], y[keep]
        center = z.mean(0)
        z = z - center
        gram = z.T @ z
        gram.diagonal().add_(3.)
        coef = torch.linalg.solve(gram, z.T @ (t - t.mean(0)))
        expected.append((x[i] - center) @ coef + t.mean(0))
    observed = leave_one_out(x, y, 3.)
    torch.testing.assert_close(observed, torch.stack(expected), atol=1e-11, rtol=1e-11)


def test_label_and_query_isolation() -> None:
    g = torch.Generator().manual_seed(12)
    x = torch.randn(130, 18, generator=g)
    q = torch.randn(130, 3, generator=g)
    y = torch.randint(3, (110,), generator=g)
    ref = features(x, y, q, 3, 1.)
    short = features(x[:111], y, q[:111], 3, 1.)
    y[5] = (y[5] + 1) % 3
    altered = features(x, y, q, 3, 1.)
    for key in ref:
        torch.testing.assert_close(ref[key][5], altered[key][5], atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(ref[key][:111], short[key], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        leave_one_out(x, q, 1.)
