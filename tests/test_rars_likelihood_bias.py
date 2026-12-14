"""A800. python -m pytest tests/test_rars_likelihood_bias.py"""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_likelihood_bias import adjusted, empirical, proposals, variance
from _rars_rei_recipe import calibrate


# ---- Closed-form expression and reference tensors on small problems
@pytest.mark.parametrize("c", [2, 5, 14])
def test_likelihood_contraction(c: int) -> None:
    torch.manual_seed(36+c)
    n, d = 23, 8
    x = torch.randn(n, c, d, dtype=torch.float64)
    beta = torch.randn(c+d, dtype=x.dtype, requires_grad=True)
    w = torch.rand(n, dtype=x.dtype)
    bias = torch.randn(c, dtype=x.dtype)
    truth = torch.arange(n) % c
    p = (bias+beta[:c]+x @ beta[c:]).softmax(1)
    keys = torch.cat((torch.eye(c, dtype=x.dtype)[None].expand(n, -1, -1), x), 2)
    z = keys - (keys*p[:, :, None]).sum(1, keepdim=True)
    h = z.flatten(0, 1).T @ (z*(p*w[:, None])[:, :, None]).flatten(0, 1) + 4.*torch.eye(c+d, dtype=x.dtype)
    v = torch.linalg.inv(h).detach()
    predicted = variance(p, z[:, :, c:], v)
    torch.testing.assert_close(predicted, ((z @ v)*z).sum(-1))
    rhs = adjusted(x, w, bias, beta, {"v": v})["v"]
    reference, = torch.autograd.grad(.5 * h.logdet(), beta)
    torch.testing.assert_close(rhs, reference)
    individual = ((p-F.one_hot(truth, c))[:, :, None]*keys).sum(1)*w[:, None]
    torch.testing.assert_close(empirical(x, truth, w, bias, beta), individual.T @ individual)


def test_crossfit_likelihood() -> None:
    torch.manual_seed(119)
    k, c, q, n = 23, 4, 8, 47
    active, omitted = torch.arange(k) % c, torch.arange(n) % c
    order = torch.randperm(k)
    split = order.tensor_split(2)[0]
    measurements = [[torch.randn(size, c, d) for d in (3, 5, 2, 2, 2)] for size in (k+q, n, q)]
    ref = calibrate(active, omitted, order, measurements)
    arms = dict(proposals(active, omitted, order, measurements))
    assert len(arms) == 13
    assert torch.equal(arms["check"].logits, ref.logits)
    assert torch.equal(arms["check"].parts, ref.parts)
    changed = active.clone()
    changed[split] = (changed[split]+1) % c
    altered = dict(proposals(changed, omitted, order, measurements))
    for name, item in arms.items():
        assert torch.isfinite(item.logits).all()
        assert torch.equal(item.logits[split], altered[name].logits[split])
        assert torch.equal(item.parts[split], altered[name].parts[split])
        if name.endswith("_bias"):
            assert torch.equal(item.parts, ref.parts)
    for name in ("observed", "expected", "volume"):
        torch.testing.assert_close(arms[name].logits+arms[name+"_reverse"].logits, 2.*ref.logits)
        torch.testing.assert_close(arms[name+"_bias"].logits+arms[name+"_slope"].logits,
                                   arms[name].logits+ref.logits)
