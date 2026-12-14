"""A800. python -m pytest tests/test_rars_similarity.py"""

from __future__ import annotations

from math import sqrt
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_similarity import Model, STATS, scalar, similarity, widened


# ---- Low-rank observable and support-only design
@pytest.mark.parametrize("m", [1, 3, 11, 29])
def test_slope_and_mask(m: int) -> None:
    torch.manual_seed(m)
    k, n, d = 17, 35, 8
    q, key, v, data = torch.randn(1, 4, n, d), torch.randn(1, 4, k, d), torch.randn(1, 4, k, d), torch.randn(n, m)
    f = Model.fit(data, k)
    gram = f.z @ f.z[:k].T
    a = q @ key.transpose(-1, -2)
    slope = (a[:, :, :k] * gram[:k]).sum((-2, -1), keepdim=True)/gram[:k].square().sum()
    torch.testing.assert_close(f.slope(q, key), slope)
    truth = ((a + slope*gram)/sqrt(d)).softmax(-1) @ v
    torch.testing.assert_close(scalar(q, key, v, f.z, slope), truth)
    rescaled = Model.fit(data * -3., k)
    torch.testing.assert_close(rescaled.slope(q, key), slope / 9.)
    torch.testing.assert_close(rescaled.project(key), f.project(key), atol=3.e-5, rtol=1.e-4)
    expanded = Model.fit(torch.cat((data, 400.*torch.randn(7, m))), k)
    torch.testing.assert_close(f.project(q), expanded.project(q))
    torch.testing.assert_close(f.project(q)[:, :, :k], f.project(q[:, :, :k]))


def test_known_direction_and_attention_scale() -> None:
    torch.manual_seed(120)
    k, n, d = 15, 32, 8
    field = Model.fit(torch.randn(n, 8), k)
    t = field.z
    z = t[None, None].expand(1, 4, n, d)
    key = z[:, :, :k]
    v = torch.randn_like(key)
    out = widened(z, key, v, z, -key)
    torch.testing.assert_close(out, v.mean(2, keepdim=True).expand_as(z))
    zero = torch.zeros_like(z)
    bank = {"off": (zero, zero[:, :, :k]), "old": (z, key), "neg": (-z, -key)}
    g = t[k:] @ t[:k].T
    record = similarity(field, bank, {"raw": -g, "delta": g, "evidence": g}, (torch.arange(k, n), torch.arange(k)))
    for name, value in (("row_product_evidence", 1.), ("both_product_evidence", 1.), ("row_product_raw", -1.),
                        ("slope_product", 1.), ("slope_native", 0.)):
        torch.testing.assert_close(record[:, STATS.index(name)], torch.full((4,), value))
    assert torch.isfinite(record).all()
