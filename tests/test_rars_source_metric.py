"""A800. python -m pytest tests/test_rars_source_metric.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_source_metric import categorical, centered, continuous, factors, sensitivity, transform
from _rars_unified import EvidenceField


# ---- Orthogonal complement and the conditional metric
@pytest.mark.parametrize("n", [1, 4, 719])
def test_source_gram(n: int) -> None:
    torch.manual_seed(n)
    x = torch.randn(n, 4, 7, dtype=torch.float64)
    x = x - x.mean(-1, keepdim=True)
    a, b = factors(x)
    torch.testing.assert_close(a @ a.T + b @ b.T, torch.eye(7, dtype=x.dtype))
    u, v = (x @ a).flatten(1), (x @ b).flatten(1)
    torch.testing.assert_close(u @ u.T + v @ v.T, x.flatten(1) @ x.flatten(1).T)
    torch.testing.assert_close((x @ a).sum(2), torch.zeros_like(x[:, :, 0]), atol=1.e-7, rtol=0.)
    if n == 1:
        assert a.abs().max() == 0.


def test_categorical_information() -> None:
    torch.manual_seed(43)
    x = torch.randn(19, 5, 7, dtype=torch.float64)
    p = torch.randn(19, 5, dtype=x.dtype).softmax(1)
    y = sensitivity(x, p)
    m = p.diag_embed() - p[:, :, None]*p[:, None, :]
    torch.testing.assert_close(y.mT @ y, x.mT @ m @ x)
    torch.testing.assert_close(y, sensitivity(x+torch.randn(19, 1, 7, dtype=x.dtype), p))


# ---- Support-only scaling and no query-dependent calibration
def test_classification_scalar_control() -> None:
    torch.manual_seed(108)
    n, k = 42, 29
    h = torch.randn(n, 64)
    z = torch.randn(n, 3, 5)
    mean = z.mean(2, keepdim=True).expand_as(z)
    p = torch.randn(n, 3).softmax(1)
    field = EvidenceField(z.flatten(1), torch.randperm(k))
    variants = dict(transform(h, field, mean, z-mean, p))
    torch.testing.assert_close(variants["direct"], field.scores)
    for fold in field.order.tensor_split(2):
        for name, y in variants.items():
            torch.testing.assert_close(centered(y[fold]).norm(), centered(field.scores[fold]).norm())
            if name.endswith("_scalar"):
                a = centered(variants[name[:-7]][fold]).view(-1, 3, 5)
                b = centered(y[fold]).view(-1, 3, 5)
                torch.testing.assert_close((a-a.mean(2, keepdim=True)).norm(), (b-b.mean(2, keepdim=True)).norm())
    out = dict(categorical(h, field, p.log()))
    assert len(out) == 16
    other = EvidenceField(z[:-3].flatten(1), field.order)
    smaller = dict(categorical(h[:-3], other, p[:-3].log()))
    for key in out:
        torch.testing.assert_close(out[key][:-3], smaller[key])


def test_regression_masked_source() -> None:
    torch.manual_seed(316)
    n, k = 41, 29
    h = torch.randn(n, 64)
    z = torch.randn(n, 11)
    pred = z[:, :1].repeat(1, 12)
    field = EvidenceField(z, torch.randperm(k))
    w = torch.randn(3, 12, dtype=torch.float64).softmax(1)
    out = dict(continuous(h, field, pred, w))
    assert len(out) == 12
    for value in out.values():
        torch.testing.assert_close(value, out["old"], atol=2.e-5, rtol=2.e-5)
