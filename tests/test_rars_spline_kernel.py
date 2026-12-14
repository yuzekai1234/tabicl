"""A800 tests for training-only spline observations and exact GCV calculations."""

from itertools import permutations

import pytest
import torch
import torch.nn.functional as F

from _rars_spline_kernel import GROUPS, MAIN, basis, extend, extract, predict, select, splines


# ---- Finite feature and moment identities
def test_ranks_indicators_and_query_independence() -> None:
    a = torch.stack((torch.arange(24), torch.arange(24)%4, torch.zeros(24)), 1).double()
    q = torch.tensor([[-10., 119., 0.], [1., 1., -1.], [88., 2., 0.]], dtype=torch.float64)
    z = splines(a, q)
    torch.testing.assert_close(z[:, :-len(q)].mean(1), torch.zeros_like(z[:, 0]), atol=1.e-14, rtol=0.)
    torch.testing.assert_close(z[:2, 1], z[:2, -2])
    torch.testing.assert_close(z[:, :-2], splines(a, q[:1]))
    torch.testing.assert_close(z, splines(a**3, q**3))
    torch.testing.assert_close(z[1, 0] @ z[1, 1], z[1, 0] @ z[1, 2])
    assert torch.isfinite(z).all()


def test_label_permutation_baseline() -> None:
    x = torch.tensor([[3., 7.], [6., 7.], [0., -1.], [7., 2.]])
    y = F.one_hot(torch.arange(len(x))%2).double()-.5
    z = splines(x, x[:0])
    exact = torch.stack([(z.mT @ y[list(p)]).square().sum((1, 2)) for p in permutations(range(len(y)))]).mean(0)
    theory = z.square().sum((1, 2))*y.square().sum()/(len(x)-1.)
    torch.testing.assert_close(exact, theory)
    _, _, t = select(x, y, x)
    expected = (1.+(z.mT @ y).square().sum((1, 2))/theory).sqrt()
    torch.testing.assert_close(t, expected.sort(descending=True).values)


@pytest.mark.parametrize("arm", ["mixed", "main", "uniform", "fixed"])
def test_nystrom_and_interaction_contraction(arm: str) -> None:
    g = torch.Generator().manual_seed(694)
    a = torch.randn(32, 4, 8, dtype=torch.float64, generator=g)
    q = torch.randn(7, 4, 8, dtype=torch.float64, generator=g)
    weights = a.new_tensor([3., 2., 7., 2.])
    idx = torch.tensor([14, 6, 2, 0])
    train, test = basis(a, q, weights, idx, arm)
    mass = torch.ones_like(weights) if arm == "uniform" else weights
    z = torch.cat((a, q))
    gram = sum((col @ col.T)*m for col, m in zip(z.unbind(1), mass, strict=True))/mass.sum()
    k = gram if arm == "main" else (gram+gram.square())/2.
    truth = k[len(a):, idx] @ torch.linalg.solve(k[idx][:, idx]+1.e-6*torch.eye(4, dtype=z.dtype), k[idx, :len(a)])
    torch.testing.assert_close(test @ train.T, truth)


@pytest.mark.parametrize("n,p", [(9, 15), (21, 7)])
def test_gcv_against_fitted_values(n: int, p: int) -> None:
    gen = torch.Generator().manual_seed(51)
    x, q, y = (torch.randn(*s, dtype=torch.float64, generator=gen) for s in [(n, p), (5, p), (n, 3)])
    pred, penalty = predict(x, q, y)
    a, b, t = x-x.mean(0), q-x.mean(0), y-y.mean(0)
    losses = {}
    for step in range(-4, 3):
        reg = 10.**step
        solver = torch.linalg.solve(a.T @ a+reg*torch.eye(p, dtype=x.dtype), a.T)
        hat = a @ solver
        error = (t-hat @ t).square().sum()/(n-1.-hat.trace()).square()
        losses[reg] = (float(error), y.mean(0)+b @ solver @ t)
    assert min(losses, key=lambda k: losses[k][0]) == penalty
    torch.testing.assert_close(pred, losses[penalty][1])
    assert predict(x, q, y, fixed=True)[1] == .05


def test_both_adapters_and_empty_signal() -> None:
    rng = torch.Generator().manual_seed(72)
    x = torch.randn(33, GROUPS+5, generator=rng)
    q = torch.randn(11, GROUPS+5, generator=rng)
    y = torch.arange(len(x))%3
    bills = {}
    a = extract(x, y, q, 4, 5, bills)
    b = extract(x, y, q[5:7], 4, 5, {})
    z = extract(0.*x, y, q, 0, 6, {})
    assert bills["groups"] == GROUPS and bills["mixed"]["eig_est"] > 0
    for arm in MAIN[:-1]:
        torch.testing.assert_close(a[arm][5:7], b[arm])
        torch.testing.assert_close(a[arm].mean(1), torch.zeros(11, 3), atol=1.e-6, rtol=0.)
        torch.testing.assert_close(z[arm], y.double().mean().expand(len(q)))
    old = torch.zeros(11, 4, 9)
    torch.testing.assert_close(extend(old, a, "replace", 6, 3)[..., 6:], a["mixed"])
    torch.testing.assert_close(extend(old, a, "duplicate", 6, 3)[..., 9:], old[..., 6:])
