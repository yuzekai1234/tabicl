"""Check identities and isolation for the conditional kernel, only on A800."""

import pytest
import torch

from _rars_conditional_kernel import DIRECTIONS, MODES, _amount, augment, decompose, displacements, features
from _rars_frame_write import walsh
from _rars_unified import EvidenceField


# ---- The spectrum partitions a specific finite kernel
@pytest.mark.parametrize("n,d", [(4, 32), (300, 5), (900, 1)])
def test_conditional_covariance(n: int, d: int) -> None:
    x, q = torch.randn(n, d), torch.randn(15, d)
    a, b = features(x, q)
    kernels = decompose(a, b, {})
    f, g = (kernels[name].double() for name in ("conditional", "explained"))
    eye = torch.eye(a.size(1), dtype=torch.float64)
    torch.testing.assert_close(f @ f.T, b @ torch.linalg.solve(eye+a.T @ a, b.T), atol=5.e-7, rtol=1.e-6)
    torch.testing.assert_close(f @ f.T+g @ g.T, b @ b.T, atol=5.e-7, rtol=1.e-6)
    fit, recv = features(x, q[:4])
    torch.testing.assert_close(fit, a)
    torch.testing.assert_close(recv, b[:4])


def test_receivers_and_frame_prefix_are_unchanged() -> None:
    k, n, d = 32, 52, 20
    order = torch.randperm(k)
    field = EvidenceField(torch.randn(n, d), order)
    a, b = features(torch.randn(70, 4), torch.randn(n, 4))
    extra = decompose(a, b, {})
    extra["flat"] = extra["prior"]
    changed = augment(field, extra, "conditional").scores
    assert changed.shape == (n, d+2*DIRECTIONS)
    torch.testing.assert_close(field.scores, changed[:, :d], atol=0., rtol=0.)
    for g in order.tensor_split(2):
        torch.testing.assert_close(_amount(changed[g, d:]), .5*_amount(field.scores[g]))
    altered = {key: val.clone() for key, val in extra.items()}
    altered["conditional"][k+1:] *= 1.e3
    paired = augment(field, altered, "conditional").scores
    torch.testing.assert_close(changed[:k+1], paired[:k+1], atol=0., rtol=0.)
    torch.testing.assert_close(walsh(d, 512, order.device, 5119), walsh(changed.size(1), 512, order.device, 5119)[:d])
    notes = {}
    values = displacements(torch.randn(n, 512), field, extra, 4., notes)
    assert tuple(values) == MODES and notes["writes"][0]["old"]["matmul"] > 0
    for g in order.tensor_split(2):
        torch.testing.assert_close(values["equal"][g].norm(), values["old"][g].norm())
    torch.testing.assert_close(values["old"], values["zero"], rtol=2.e-5, atol=1.e-5)


def test_constant_coordinates() -> None:
    a, b = features(torch.ones(22, 4), torch.ones(14, 4))
    extra = decompose(a, b, {})
    # cos(0)/sqrt(32) need not be exactly equal to its repeated double-precision mean.
    for v in extra.values():
        torch.testing.assert_close(v, torch.zeros_like(v), rtol=0., atol=1.e-14)
        torch.testing.assert_close(v, v[:1].expand_as(v), rtol=0., atol=0.)
