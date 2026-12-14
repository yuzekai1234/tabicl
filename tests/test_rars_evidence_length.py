"""On A800: PYTHONPATH=src:.:scripts python -m pytest -q tests/test_rars_evidence_length.py."""

from dataclasses import replace

import pytest
import torch

from _rars_column_depth import encode
from _rars_evidence_length import MODES, plan, report_size, skill
from _rars_lab import frozen
from _rars_reg_model import Context, Frozen, View
from study_rars_column_depth import CFG


def test_explained_support_variance() -> None:
    y = torch.eye(5)
    assert skill(y, y) == 1.
    assert skill(y, y.mean(0).expand_as(y)) == pytest.approx(0., abs=1.e-15)
    assert skill(y, y.roll(1, 0)) == 0.
    z = torch.arange(5).float()
    assert skill(z, (z+z.mean())/2) == pytest.approx(.75)
    assert skill(0.*z, z) == 0.
    with pytest.raises(ValueError):
        skill(z, y)
    with pytest.raises(ValueError):
        skill(z, z*float("nan"))


@pytest.mark.parametrize("name", MODES)
def test_length_plan(name: str) -> None:
    setting = plan(name, 400, 100, .5)
    assert setting.k == 100
    if name in ("skill", "both", "half"):
        assert setting.icl == (200,)*12
    if name in ("inverse", "negative"):
        assert setting.icl == (50,)*12
    if name == "full_at_k":
        assert setting.source == (400,)*3 and setting.column == (100,)*3
    if name not in ("full", "full_at_k", "first_at_k"):
        assert setting.source == (100,)*3


@torch.no_grad()
def test_failure_restores_all_hooks() -> None:
    model, _ = frozen()
    attn = model.col_embedder.tf_col.blocks[0].multihead_attn1.attn.ssmax_layer
    count = len(attn._forward_pre_hooks)
    cfg = plan("full_at_k", 39, 10, .5)
    with pytest.raises(ValueError, match="Mismatched bank"):
        with report_size(model, replace(cfg, source=(10,)*3), True):
            encode(model, CFG, torch.randn(45, 11, device="cuda"),
                   torch.arange(39, device="cuda")%3, 10, cfg.data, "first")
    assert len(attn._forward_pre_hooks) == count


@torch.no_grad()
def test_lengths_do_not_change_actual_matrix_shapes() -> None:
    engine = Frozen()
    x, y = torch.randn(86, 10, device="cuda"), torch.randn(81, device="cuda")
    real = View(torch.cat((x[:21], x[81:])), y[:21], 0., 1.)
    initial = engine.encode(real)
    states = {}
    for name in MODES:
        p = plan(name, 81, 21, .6)
        with report_size(engine.model, p, True):
            obj = encode(engine.model, engine.cfg, x, y, 21, p.data, engine.precision)
        ctx = Context(engine, real, *obj)
        with report_size(engine.model, p, False):
            states[name] = ctx.predict()
        if p.data == "native":
            assert ctx.bill == initial.bill
    assert (states["native"] == initial.predict()).all()
    assert (states["native"] != states["skill"]).any()
    assert (states["full"] != states["full_at_k"]).any()
    assert (states["native"] != states["size"]).any()
