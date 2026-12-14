"""A800 tests for the two-fold matching objective and support isolation."""

from __future__ import annotations

import pytest
import torch

from _rars_links import _fourier
from _rars_matched_folds import BASE, CLASS_ONLY, STATS, Queries, _Balance, candidates, categorical, continuous
import _rars_rei_recipe as recipe
from _rars_unified import EvidenceField


# ---- Direct solution on the primal side, independent of the production implementation
@pytest.mark.parametrize("k,d", [(4, 13), (16, 16), (31, 18), (45, 12), (97, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normal_equations(k: int, d: int, dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(k)

    def x(n: int) -> torch.Tensor:
        return torch.randn(n, d, generator=gen, dtype=dtype)

    a, b = x(k).tensor_split(2)
    base, one, two = (x(6) for _ in range(3))
    op = _Balance((a, b))
    actual = op.apply(base, (one, two))
    m, n = a.double().T@a.double()/k, b.double().T@b.double()/k
    gamma = ((m+n)@(m+n)).trace()/(m+n).trace()
    torch.testing.assert_close(gamma, op.gamma)
    rhs = one.double()@m+two.double()@n+gamma*base.double()
    direct = torch.linalg.solve(m+n+gamma*torch.eye(d, dtype=torch.float64), rhs.T).T
    torch.testing.assert_close(actual, direct.to(actual))
    pooled = op.apply(base, ((one+two)/2, (one+two)/2))
    swapped = op.apply(base, (two, one))
    stats = op.audit(base, (one, two), dict(matched=actual, swapped=swapped, pooled=pooled))

    def loss(y: torch.Tensor) -> torch.Tensor:
        data = ((y.double()-one)@a.double().T).square().sum()+((y.double()-two)@b.double().T).square().sum()
        return data/k+gamma*(y.double()-base).square().sum()

    for i, value in enumerate((actual, swapped, pooled)):
        torch.testing.assert_close(stats[i+2], loss(value)/loss(base))
    assert loss(actual) <= min(loss(base), loss(pooled), loss(swapped))+1.e-10
    symmetric = _Balance((b, a)).apply(base, (two, one))
    torch.testing.assert_close(actual, symmetric)
    assert torch.equal(op.apply(base, (base, base)), base)
    null = _Balance((a*0., b*0.))
    assert torch.equal(null.apply(base, (one, two)), base)


def test_no_batch_interaction() -> None:
    torch.manual_seed(813)
    k, q, d, p = 11, 7, 32, 6
    x, t = torch.randn(k+q, d), torch.randn(k+q, p)
    order = torch.randperm(k)
    pair = tuple(torch.randn(q, p) for _ in range(2))
    field = EvidenceField(t, order)
    record = []
    args = Queries(pair, pair)
    a = dict(candidates(x, field, args, 4., record))
    b = dict(candidates(x[:k+1], EvidenceField(t[:k+1], order),
                        Queries(tuple(v[:1] for v in pair), tuple(v[:1] for v in pair)), 4., record))
    assert list(a) == [*BASE, *CLASS_ONLY] and tuple(record[0].shape) == (len(STATS),)
    ref = recipe.update(x, field)
    assert torch.equal(a["old"], ref)
    for key, value in a.items():
        assert torch.equal(value[:k], ref[:k])
        torch.testing.assert_close(value[k], b[key][k], rtol=1.e-5, atol=1.e-5)
    torch.testing.assert_close(a["length"].norm(dim=1), ref.norm(dim=1))
    with pytest.raises(ValueError):
        candidates(x, EvidenceField(t, order*0), args, 4., record)


def test_regression_coefficients() -> None:
    torch.manual_seed(211)
    k, q = 13, 5
    order = torch.randperm(k)
    b, w = torch.randn(k+q, 7, dtype=torch.double), torch.rand(3, 7, dtype=torch.double)
    w = w/w.sum(1, keepdim=True)
    t = torch.empty(k+q)
    for rows, a in zip((*order.tensor_split(2), slice(k, None)), w, strict=True):
        t[rows] = ((b[rows]@a-1.)/3.).float()
    field = EvidenceField(torch.cat((t[:, None], .5*_fourier(t)), 1), order)
    query = continuous(1., 3., field, b, w)
    for z, expected in zip(query.main, w[:2], strict=True):
        torch.testing.assert_close(z[:, 0], ((b[k:]@expected-1.)/3.).float())
    with pytest.raises(AssertionError):
        continuous(1., 3., field, b, w.flip(0))


def test_categorical_query_blocks() -> None:
    torch.manual_seed(123)
    k, q, c = 11, 6, 3
    order = torch.randperm(k)
    labels, u = torch.arange(k)%c, torch.arange(3*k)%c

    def fake(n: int) -> list[torch.Tensor]:
        return [torch.randn(n, c, 2) for _ in range(5)]

    groups = [fake(k+q), fake(3*k), fake(q)]
    first = recipe.calibrate(labels, u, order, groups)
    full = torch.cat((labels, u))
    field = recipe.categorical(full, labels, first, order)
    initial = categorical(full, labels, u, first, field, groups)
    for z in groups[2]:
        z[1:] += torch.randn_like(z[1:])
    second = recipe.calibrate(labels, u, order, groups)
    field2 = recipe.categorical(full, labels, second, order)
    later = categorical(full, labels, u, second, field2, groups)
    assert torch.equal(field.scores[:k], field2.scores[:k])
    for a, b in zip(initial.main, later.main, strict=True):
        torch.testing.assert_close(a[0], b[0])
    for a, b in zip(initial.omitted, later.omitted, strict=True):
        torch.testing.assert_close(a, b)
