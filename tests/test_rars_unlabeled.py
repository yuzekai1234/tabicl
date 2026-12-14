"""On A800: PYTHONPATH=src:.:scripts python -m pytest -q tests/test_rars_unlabeled.py."""

import pytest
import torch

import _rars_rei_recipe as recipe
from _rars_lab import frozen
from _rars_reg_model import Frozen
from _rars_unified import EvidenceField
from _rars_unlabeled import MODES, added, candidates, paired_input
from _selective_neural_flops import NeuralSpec
from study_rars_column_depth import CFG
from tabicl._model._tiled_context import tiled_rows


@pytest.mark.parametrize("classification", (True, False))
@torch.no_grad()
def test_cached_support_replay(classification: bool) -> None:
    if classification:
        model, config, precision = frozen()[0], CFG, "first"
    else:
        engine = Frozen()
        model, config, precision = engine.model, engine.cfg, engine.precision
    k = 31
    torch.manual_seed(336)
    x = torch.randn(38, 14, device="cuda")
    y = torch.arange(k, device="cuda").float()%3 if classification else torch.randn(k, device="cuda")
    h, other, cost = paired_input(model, config, x, y, precision, 112)
    assert torch.equal(h, tiled_rows(model, x[None], y[None], config, precision, 112))
    assert not torch.equal(h[0, :k], other)
    assert cost == added(NeuralSpec.read(model), k, x.size(1), 112)
    assert cost["decoder"] == 0 and sum(v for k, v in cost.items() if k.startswith("icl_")) == 0
    z = x.clone()
    z[-1] += 100.
    changed, neutral, _ = paired_input(model, config, z, y, precision, 112)
    assert torch.equal(h[:, :-1], changed[:, :-1])
    assert torch.equal(other, neutral)
    direct = tiled_rows(model, torch.cat((x, x[:k]))[None], y[None], config, precision, 112)
    torch.testing.assert_close(other.float(), direct[0, -k:].float(), atol=.01 if classification else .0001, rtol=.01)


@pytest.mark.parametrize("size", (11, 652))
def test_maps_and_separate_queries(size: int) -> None:
    torch.manual_seed(size)
    x, y = torch.randn(size+20, 512), torch.randn(size, 512)
    t, order = torch.randn(size+20, 21), torch.randperm(size)
    field = EvidenceField(t, order)
    d = dict(candidates(x, y, field, 4.))
    assert tuple(d) == MODES and torch.equal(d["old"], recipe.update(x, field))
    assert torch.equal(d["support"][:size], d["paired"][:size])
    assert torch.equal(d["support"][size:], d["old"][size:])
    assert torch.equal(d["queries"][size:], d["paired"][size:])
    assert torch.equal(d["queries"][:size], d["old"][:size])
    for a, b in (("direction", "old"), ("length", "paired")):
        torch.testing.assert_close(d[a].norm(dim=1), d[b].norm(dim=1))
    changed = x.clone()
    changed[-1] += 7.
    t[-1] *= 2.
    more = dict(candidates(changed, y, field, 4.))
    for name in MODES:
        assert torch.equal(d[name][:-1], more[name][:-1])
    same = dict(candidates(x, x[:size], field, 4.))
    for name in ("paired", "mid", "center", "shuffle"):
        assert torch.equal(same[name], same["old"])
