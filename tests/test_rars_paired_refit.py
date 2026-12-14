"""Query-only calibration invariants. Run on A800 using pytest tests/test_rars_paired_refit.py."""

import pytest
import torch

import _rars_rei_recipe as recipe
from _rars_paired_refit import MODES, _shuffle, candidates
from study_rars_paired_refit import split


# ---- Identity and visibility
def test_paired_assignments() -> None:
    n, ids = 31, torch.arange(0, 31, 4)
    folds = torch.randperm(n-len(ids)).tensor_split(3)
    records = split(ids, n, folds)
    for ref, hold, _, _ in records:
        assert torch.equal(ref[-len(ids):], ids)
        assert torch.equal(torch.cat((ref, hold)).sort().values, torch.arange(n))
    with pytest.raises(ValueError):
        split(ids, n, (folds[1], folds[1], folds[2]))
    y = torch.arange(31) % 5
    perm = _shuffle(y)
    assert torch.equal(y[perm], y) and torch.equal(perm.sort().values, torch.arange(len(y)))


@pytest.mark.parametrize("c", [2, 11])
def test_calibration_never_writes_the_support(c: int) -> None:
    rng = torch.Generator().manual_seed(217)
    y, u = torch.arange(31)%c, torch.arange(91)%c
    order = torch.randperm(len(y), generator=rng)

    def measurements(rows: int) -> list:
        return [torch.randn((rows, c, d), generator=rng) for d in (6, 3, 4, 1, 2)]

    design = [measurements(len(y)+7), measurements(len(u)), measurements(7)]
    old = recipe.calibrate(y, u, order, design)
    correction = measurements(len(u))
    meter = {}
    cases = dict(candidates(y, u, order, design, correction, old, meter))
    assert tuple(cases) == MODES and set(meter) == set(MODES)
    fixed = torch.cat((u, y))
    hidden = torch.randn((len(y)+7, 512), generator=rng)
    original = recipe.update(hidden, recipe.categorical(fixed, y, old, order))
    for value in cases.values():
        field = recipe.categorical(fixed, y, value, order)
        d = recipe.update(hidden, field)
        assert torch.equal(d[:len(y)], original[:len(y)])
    assert not torch.equal(cases["paired"].parts[len(y):], old.parts[len(y):])
    assert torch.equal(cases["old"].parts, old.parts)
    for x in design[2]:
        x[2:] *= 50.
    altered = dict(candidates(y, u, order, design, correction, recipe.calibrate(y, u, order, design), {}))
    for key, read in cases.items():
        assert torch.equal(read.logits[:len(y)+2], altered[key].logits[:len(y)+2])
