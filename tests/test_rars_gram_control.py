"""A800 checks for the operator in study_rars_functional.py, mode gram."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_frame_write import walsh
from _rars_gram_control import _occupied, candidates, polar, quiet, replace
from _rars_rei_recipe import update
from _rars_unified import EvidenceField


# ---- Bilateral identity including the native component displaced by the new channel
@pytest.mark.parametrize("k", [7, 55])
def test_subspace_replacement(k: int) -> None:
    torch.manual_seed(4)
    x = torch.randn(k, 32, dtype=torch.float64)
    y = torch.randn(k, 7, dtype=torch.float64)
    w = walsh(7, 32, x.device, 123).double()
    # The float32 Walsh amplitude 1/sqrt(32) is rounded before promotion.
    # Verify that tolerance separately, then test the identity at float64 precision.
    torch.testing.assert_close(w @ w.T, torch.eye(7, dtype=x.dtype), rtol=5.e-8, atol=1.e-14)
    w = w / w.norm(dim=1, keepdim=True)
    for f in (w, quiet(x, w), polar(torch.randn_like(w))):
        torch.testing.assert_close(f @ f.T, torch.eye(7, dtype=x.dtype))
        base = x @ f.T
        n = x + replace(x, y, f)
        torch.testing.assert_close(n @ f.T, y)
        torch.testing.assert_close(n @ n.T, x @ x.T + y @ y.T - base @ base.T)
        torch.testing.assert_close(x + replace(x, -y, f), n - 2. * y @ f)
        hold = _occupied(y, base)
        z = x + replace(x, y, f, hold)
        torch.testing.assert_close(z @ f.T, y + base - base @ hold)
        assert torch.all(torch.linalg.eigvalsh(hold) > 0.)
        assert torch.all(torch.linalg.eigvalsh(hold) <= 1.)
        zero = torch.zeros_like(y)
        torch.testing.assert_close(replace(x, zero, f, _occupied(zero, base)), torch.zeros_like(x))


@pytest.mark.parametrize("width,lam", [(1, 8.), (10, 4.)])
def test_support_only_fit_and_native_control(width: int, lam: float) -> None:
    torch.manual_seed(33)
    k = 35
    order = torch.randperm(k)
    x, y = torch.randn(47, 64), torch.randn(47, width)
    field = EvidenceField(y, order, .95)
    baseline = dict(candidates(x, field, lam))
    torch.testing.assert_close(baseline["flat_innovation"], update(x, field, lam=lam))
    iso = update(x, field, "isometric", lam=lam)
    torch.testing.assert_close(baseline["flat"], iso)
    extended = dict(candidates(
        torch.cat((x, torch.randn(8, 64) * 1000.)),
        EvidenceField(torch.cat((y, torch.randn(8, width) * 1000.)), order, field.confidence), lam,
    ))
    assert len(baseline) == len(extended) == 16
    for key, step in baseline.items():
        torch.testing.assert_close(step, extended[key][:len(x)], atol=2.e-5, rtol=2.e-5)
