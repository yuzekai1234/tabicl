"""On A800: python -m pytest tests/test_rars_rei_recipe.py"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _rars_rei_recipe as recipe
from _rars_reg_reader import Evidence
from _rars_unified import EvidenceField


# ---- Shift, permutation and strict pairing
@pytest.mark.parametrize("c", [2, 7, 13])
def test_class_receiver_exclusion(c: int) -> None:
    torch.manual_seed(203)
    k, n, q = 40, 75, 6
    y = torch.arange(k) % c
    u = torch.arange(n) % c
    order = torch.randperm(k)
    sources = [[torch.randn(r, c, d) for d in (3, 2, 4, 1, 2)] for r in (k+q, n, q)]
    original = recipe.calibrate(y, u, order, sources)
    left, right = order.tensor_split(2)
    altered = y.clone()
    altered[left] = (altered[left] + 1) % c
    changed = recipe.calibrate(altered, u, order, sources)
    assert torch.equal(original.logits[left], changed.logits[left])
    assert torch.equal(original.parts[left], changed.parts[left])
    assert not torch.equal(original.logits[right], changed.logits[right])
    h = torch.randn(k+q, 128)
    field = recipe.categorical(torch.cat((y, u)), y, original, order)
    assert field.scores.shape == (k+q, 5*c)
    d = recipe.update(h, field)
    revised = [[v.clone() for v in a] for a in sources]
    revised[0][-1][-1] += torch.randn(c, 2)
    revised[2][0][-1] += torch.randn(c, 3)
    other = recipe.calibrate(y, u, order, revised)
    field_new = recipe.categorical(torch.cat((y, u)), y, other, order)
    assert torch.equal(field.scores[:-1], field_new.scores[:-1])
    assert torch.equal(d[:-1], recipe.update(h, field_new)[:-1])
    assert not torch.equal(field.scores[-1], field_new.scores[-1])


def _example() -> Evidence:
    rng = np.random.default_rng(315)
    scores = torch.tensor(rng.standard_normal(60))
    spread = np.abs(rng.standard_normal(20))
    return Evidence(scores, torch.arange(40), rng.standard_normal(20), spread, .31, {}, {})


def test_regression_alpha_and_shared_refit() -> None:
    read = _example()
    x, y = read.refit * .3, 1.-read.refit
    sd = np.arange(len(x), dtype=float)/10.
    w = recipe.weight(sd, read)
    assert np.all((w >= 0.) & (w <= 1.))
    a, b = (recipe.combine(v, w, read) for v in (x, y))
    np.testing.assert_allclose(b-a, (1.-w)*(y-x), rtol=1.e-11, atol=1.e-11)
    read.refit *= 10.
    assert np.array_equal(w, recipe.weight(sd, read))
    with pytest.raises(ValueError):
        recipe.combine(x, w[:-1], read)
    field = recipe.continuous(.2, 1., read, .75)
    assert field.scores.shape == (60, 33)
    torch.testing.assert_close(field.scores[:, 0], read.coordinates(.2, 1.))
    torch.testing.assert_close(field.scores[:, 1:].norm(dim=1), torch.full((60,), .5))


def test_core_path_and_controls() -> None:
    torch.manual_seed(2089)
    h = torch.randn(75, 64)
    field = EvidenceField(torch.randn(75, 20), torch.randperm(43))
    original = (h.clone(), field.scores.clone(), field.order.clone())
    d = {arm: recipe.update(h, field, arm) for arm in (*recipe.COMPONENTS, "proposed")}
    assert torch.equal(d["flip"], -d["proposed"])
    torch.testing.assert_close(d["proposed"], d["no_native"] + d["no_frame"], atol=1.e-5, rtol=1.e-5)
    assert torch.equal(d["proposed"][43:], d["shuffle"][43:])
    for subset in field.order.tensor_split(2):
        assert torch.equal(d["shuffle"][subset].sort(0).values, d["proposed"][subset].sort(0).values)
    for a, b in zip(original, (h, field.scores, field.order), strict=True):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        recipe.update(h, field, "unknown")
