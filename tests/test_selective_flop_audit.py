"""A800: python -m pytest tests/test_selective_flop_audit.py."""

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_audit as audit
import _selective_flop_context as work
import report_selective_flops as report
from test_selective_flop_context import _fixture


def _bills() -> tuple:
    model = _fixture()
    full, direct = work.full(model)
    config = Namespace(profiles=[4], kinds=["union"], rules=["resolution"], seeds=[17])
    rows = list(work.draw(model, full, 115, 17, config.kinds, config.rules))
    for r in [direct, *rows]:
        dense = r["arm"] == "full"
        r.update(trial=0 if dense else 17, divisor=1 if dense else 4, dataset="test", suite="fixture", family="x",
                 strict_source=False, row_key="split", split="a", d=6, columns=6, c=3, n=460, q=13,
                 auc=.7 if dense else .8, logloss=.4 if dense else .6, acc=.5)
    return [direct, *rows], audit.architecture(model.spec.metadata()), config


def test_complete_draw_and_reference_comparisons():
    rows, model, cfg = _bills()
    data = pd.DataFrame([audit.audit(r, model) for r in rows])
    report._validate(data, cfg)
    table = report._tables(report._pairs(data))
    assert len(table) == 7
    summary = report._summary(table)
    method = summary[summary.arm == "union_resolution"].iloc[0]
    assert method.d_auc == pytest.approx(10.)
    assert method.d_logloss == pytest.approx(.2)
    assert method.late_auc == method.input_auc == 0.
    assert method.enhanced_delta < 0 < method.late_delta
    assert method.actual_k == .25 and method.joint == 0
    with pytest.raises(ValueError):
        report._validate(data.iloc[:-1], cfg)


def test_unbilled_work_or_altered_scope_fails():
    rows, model, _ = _bills()
    for key, item in [("neural", "icl_qk"), ("trace", "support"), ("reader", "total"),
                      ("neural_shapes", 0)]:
        row = deepcopy(rows[-1])
        if key == "neural":
            row[key][item] += 1
        elif key == "trace":
            row[key][item][6] -= 1
        elif key == "neural_shapes":
            row[key][item][-1] += 1
        else:
            row[key][item]["matmul"] -= 1
        with pytest.raises(ValueError):
            audit.audit(row, model)

def test_extension_comparisons_remain_paired():
    for rule in ("turn", "rotate_slow", "resolution"):
        name = "union_" + rule
        assert report._reference(name, "input") == name + "_input"
        assert report._reference(name, "enhanced") == "union_full"
        assert report._reference(name, "late") == "union_late"
        assert report._reference(name + "_input", "input") == ""
    assert report._reference("union_full", "enhanced") == ""
    assert report._reference("union_late", "enhanced") == "union_full"
