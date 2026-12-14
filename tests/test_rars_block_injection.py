"""Delete-one-block calibration and objective checks on the A800."""

import pytest
import torch

import _rars_block_injection as blk
import _rars_rei_recipe as recipe
from _rars_unified import EvidenceField


# ---- Convex problem and invariants
@pytest.mark.parametrize("n,d", [(1, 5), (4, 8), (8, 8), (60, 16)])
def test_scatter_and_optimum(n: int, d: int) -> None:
    rng = torch.Generator().manual_seed(71)
    target = torch.randn(n, d, generator=rng).double()
    draws = torch.randn(3, n, d, generator=rng).double()
    s, c = blk._scatter(target, draws)
    l = torch.eye(n, dtype=torch.double)-1./n
    torch.testing.assert_close(s, target.T@l@target)
    avg = draws.mean(0)
    direct = sum((a-avg).T@l@(a-avg) for a in draws)*2./3.
    torch.testing.assert_close(c, direct)
    b = blk._filter(s, c)
    test, obj = blk._quality(s, c, b)
    assert test < 1.e-8 and obj <= 1.+1.e-8
    if n > 1:
        fixed = s+torch.eye(d, dtype=torch.double)*s.trace()/d
        torch.testing.assert_close((fixed+c)@b, fixed)
    else:
        assert torch.equal(b, torch.eye(d, dtype=torch.double))


def test_query_isolation_and_reference() -> None:
    torch.manual_seed(314)
    k, q, d, p = 11, 7, 32, 8
    x = torch.randn(k+q, d)
    t = torch.randn(k+q, p)
    field = EvidenceField(t, torch.randperm(k))
    sample = torch.randn(3, k+q, p)
    record = []
    base = recipe.update(x, field)
    seeds = blk.Blocks(t, sample, {})
    a = dict(blk.candidates(x, field, seeds, 4., record))
    assert tuple(a) == blk.BASE and record[0].shape == (3, len(blk.STATS))
    assert torch.equal(a["old"], base)
    assert torch.equal(a["support"][k:], base[k:]) and torch.equal(a["query"][:k], base[:k])
    assert torch.equal(a["support"][:k], a["matrix"][:k]) and torch.equal(a["query"][k:], a["matrix"][k:])
    sample[:, k+1:] += 2.
    b = dict(blk.candidates(x, field, seeds, 4., []))
    for name, result in a.items():
        assert torch.equal(result[:k+1], b[name][:k+1])
    repeat = t[None].repeat(3, 1, 1)
    with pytest.raises(ValueError):
        blk.candidates(x, field, blk.Blocks(t, repeat[:2], {}), 4., [])
    same = blk.candidates(x, field, blk.Blocks(t, repeat, {}), 4., [])
    for name, result in same:
        torch.testing.assert_close(result, base, atol=1.e-5, rtol=1.e-5)


def test_categorical_calibration() -> None:
    torch.manual_seed(71)
    k, q, c = 12, 5, 3
    y, u, order = torch.arange(k)%c, torch.arange(3*k)%c, torch.randperm(k)
    full = torch.cat([y, u])

    def draw(n: int) -> list[torch.Tensor]:
        return [torch.randn(n, c, 2) for _ in range(5)]

    design = [draw(k+q), draw(3*k), draw(q)]
    score = recipe.calibrate(y, u, order, design)
    field = recipe.categorical(full, y, score, order)
    subs = [x[None].repeat(3, 1, 1, 1) for x in design[0]]
    reference = blk.categorical(full, y, u, score, field, design, subs)
    for estimate in reference.values:
        torch.testing.assert_close(reference.anchor, estimate)
    for group in subs:
        group[:, k+1:] += 4.
    changed = blk.categorical(full, y, u, score, field, design, subs)
    assert torch.equal(reference.values[:, :k+1], changed.values[:, :k+1])


def test_regression_calibration() -> None:
    torch.manual_seed(171)
    k = 14
    order = torch.randperm(k)
    basis, weights = torch.randn(28, 22).double(), torch.randn(3, 22).double()
    labels = torch.empty(28, dtype=torch.double)
    for ref, w in zip((*order.tensor_split(2), slice(k, None)), weights, strict=True):
        labels[ref] = basis[ref]@w
    field = recipe.real_field(((labels-.1)/2).float(), order, .8, recipe.KERNEL)
    trials = basis.unsqueeze(0).repeat(3, 1, 1)
    records = blk.continuous(.1, 2., field, weights, basis, trials)
    for estimates in records.values:
        torch.testing.assert_close(estimates, field.scores)
