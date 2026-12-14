"""A800: python -m pytest tests/test_selective_backward.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from study_selective_backward import METHODS, _summarize, _write
from tabicl._model._anchor_posterior import RowMessage


def _example(k: int = 17, d: int = 6) -> tuple[torch.Tensor, RowMessage]:
    rng = torch.Generator().manual_seed(19)
    h = torch.randn(1, k + 6, d, generator=rng, requires_grad=True)
    z = torch.randn(k + 6, 3, generator=rng)
    return h, RowMessage(z, k, .5, fold_order=torch.randperm(k, generator=rng))


@pytest.mark.parametrize("k,d", [(2, 9), (17, 6), (28, 60)])
def test_projection_forward(k: int, d: int) -> None:
    h, msg = _example(k, d)
    straight = _write(h, msg, True)
    fully = _write(h, msg, False)
    torch.testing.assert_close(fully, straight, rtol=2e-5, atol=2e-5)
    assert fully.requires_grad and not straight.requires_grad
    assert torch.isfinite(torch.autograd.grad(fully.square().sum(), h)[0]).all()


def test_projection_directional_derivative() -> None:
    h, msg = _example()
    direction = torch.cos(h.detach())
    direction /= direction.norm()
    scalar = lambda x: _write(x, msg, False).square().sum()
    deriv = (torch.autograd.grad(scalar(h), h)[0] * direction).sum()
    with torch.no_grad():
        eps = .005
        approx = (scalar(h + eps * direction) - scalar(h - eps * direction)) / (2 * eps)
    torch.testing.assert_close(deriv, approx, rtol=.012, atol=.003)


def test_active_derivative_excludes_queries_and_opposite_fold() -> None:
    h, msg = _example()
    left, right = msg.fold_order.tensor_split(2)
    grad = torch.autograd.grad(_write(h, msg, False)[:, left].square().sum(), h)[0]
    assert grad[:, right].count_nonzero() == grad[:, msg.active:].count_nonzero() == 0
    assert grad[:, left].count_nonzero() > 0


def test_compute_cost_reuse_and_missing_pairs() -> None:
    data = pd.DataFrame([
        dict(n=1024, d=3, k=256, q=256, classes=3, repeats=2, cache_mib=3., build_ms=8., rep=r,
             method=m, total_ms=8. if m == "full" else 2., forward_ms=1., backward_ms=1., extra_mib=42.,
             loss=.9, col_embedder=1., row_interactor=1., icl_predictor=1.)
        for r in range(2) for m in METHODS
    ])
    df = _summarize(data).set_index("method")
    assert df.loc["cached", "speedup_4x_reuse"] == 2.
    assert df.loc["rebuild", "speedup_4x_reuse"] == 4.
    with pytest.raises(ValueError, match="Incomplete"):
        _summarize(data.iloc[:-1])
    data.loc[data.method == "detached", "loss"] += .01
    with pytest.raises(ValueError, match="mismatch"):
        _summarize(data)
