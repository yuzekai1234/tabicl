"""Offline reference calculations on A800.

    python -m pytest -q tests/test_rars_mid_formal.py
"""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from report_rars_mid_formal import ALL, REFERENCES, _extra, _price, summarize
from report_rars_midpoint import _interactions
from study_rars_mid_formal import ARMS, _factorial, _states


# ---- Freeze every original coordinate before a treatment and retain label-rounding order
def test_mid_states() -> None:
    rng = torch.Generator().manual_seed(41)
    h = torch.randn(1, 9, 8, dtype=torch.float16, generator=rng)
    active = torch.randn(1, 5, 8, dtype=torch.float16, generator=rng)
    d = torch.randn(9, 8, dtype=torch.float32, generator=rng)
    expected = torch.cat((active, h[:, 5:]), 1)
    off, on = _states(active, h, d, 5)
    assert torch.equal(off, expected)
    assert torch.equal(on, (expected.float()+d).half())
    with pytest.raises(ValueError):
        _states(active, h, d, 6)


def test_mid_natural_control_is_never_a_late_intervention() -> None:
    cfg = SimpleNamespace(ICL_CONFIG=SimpleNamespace(use_amp=False))
    table = SimpleNamespace(model=SimpleNamespace(icl_predictor=None), config=cfg, c=2,
                            clf=SimpleNamespace(softmax_temperature=1.))
    hidden = torch.zeros(1, 9, 8)
    ctx = SimpleNamespace(hidden=hidden, active=hidden[:, :5])
    head = SimpleNamespace(table=table, ctx=ctx, raw=torch.zeros(4, 2))
    seen = []

    def fake(pred, source, labels, prob, layer, action):
        seen.append((layer, action, int(source[0, 0, 0].item())))
        charge = (layer, 8, 9, 5, 64, 8, 4*8*9*5*8) if layer else None
        return source, charge

    with patch("study_rars_mid_formal.forward", fake):
        values, ledger = _factorial(head, 5, torch.ones_like(hidden[0]), torch.zeros(5, 2), torch.zeros(9, 2))
    assert set(values) == {"late", "proposed", *ARMS}
    assert seen == [(0, "", 0), (0, "", 1), (6, "pad", 0), (6, "uniform", 0),
                    (6, "pad", 1), (6, "uniform", 1)]
    assert ledger["layer"] == 6


# ---- Resource labels include the base reader, even for the intervention without output fusion
@pytest.mark.parametrize("classes", [2, 8, 9, 11, 90])
def test_mid_price(classes: int) -> None:
    k, q = 13, 15
    v = pd.Series(dict(late_flops=1450, proposed_flops=1610, write_flops=1610))
    m = 8*((classes+7)//8)
    bill = dict(layer=6, heads=8, rows=k+q, keys=k, head=64, extra=m, matrix=4*8*(k+q)*k*m)
    e = _extra(bill, classes, k, q)
    assert _price(v, "base_pad_write", e) == (1450+e, e)
    assert _price(v, "base_uniform", e) == (1450+e, e)
    assert _price(v, "pad", e) == (1610+e, e)
    assert _price(v, "uniform_write", e) == (1610+e, e)
    assert _price(v, "write", e) == (1610, 0)
    with pytest.raises(ValueError):
        _extra(dict(bill, matrix=e//2), classes, k, q)
    with pytest.raises(ValueError):
        _extra(dict(bill, layer=5), classes, k, q)


def test_mid_directions() -> None:
    rows = []
    for c in (2, 4):
        for method in (*ALL, *REFERENCES):
            t = int(method == "uniform")
            rows.append(dict(name=str(c), suite="tabarena", method=method, classes=c, n=700,
                             full=1000., matrix=200., extra=t, acc=.83+.01*t, auc=.90+.002*t, logloss=.28-.005*t))
    _, pairs = summarize(pd.DataFrame(rows))
    panel = pairs[pairs.control.eq("pad") & pairs.method.eq("uniform") & pairs.band.eq("all")]
    assert len(panel) == 3 and (panel.wins == panel.tables).all()
    assert panel.set_index("metric").gain.to_dict() == pytest.approx(dict(acc=1., auc=.002, logloss=.005))


def test_mid_interaction_reference() -> None:
    common = dict(family="regression", study="rmid1", protocol="single", suite="dev", dataset="test",
                  metric="rmse", contrast="fixed0", reference=6., candidate=5., symmetric=1., delta_r2=.01)
    frame = pd.DataFrame([dict(**common, arm=name, gain=value) for name, value in
                          [("bias", 3.), ("fitted", 2.), ("error", 2.), ("query", 1.), ("support", 2.),
                           ("both", 8.), ("bias_only", 3.), ("write", 4.)]])
    out = _interactions(frame).set_index("arm")
    assert out.loc["operator_interaction", "gain"] == pytest.approx(1.)
    assert out.loc["receiver_interaction", "gain"] == pytest.approx(0.)
    assert out.loc["label_interaction", "gain"] == pytest.approx(-1.)
    frame.loc[frame.arm == "write", "reference"] = 1.
    with pytest.raises(ValueError):
        _interactions(frame)
