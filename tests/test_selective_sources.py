"""A800: python -m pytest tests/test_selective_sources.py."""

from argparse import Namespace
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_context as work
from _selective_flop_audit import audit
import _selective_sources as sources
import report_selective_flops as report
import study_selective_reliability as entry
from test_selective_flop_context import _fixture


# ---- Restore all original channels before deriving the evidence ablations
@pytest.mark.parametrize("kind", ["base", "pair", "union"])
def test_identical_parent_readers(kind):
    table = _fixture()
    ids, _ = work._select(table, 115, 71, False)
    old, order, bill = work._prior(table, ids, 71, kind)
    new, scores, updated = sources.prepare(table, ids, 71, kind)
    torch.testing.assert_close(old, scores)
    torch.testing.assert_close(order, new.order)
    assert updated["total"]["matmul"] == bill["total"]["matmul"]


def test_gate_controls_and_ledger():
    table = _fixture()
    dense, ref = work.full(table)
    cfg = Namespace(kinds=["base", "union"], rules=list(entry.RULES), seeds=[17], profiles=[4])
    rows = [ref, *entry._draw(table, dense, 115, 17, cfg.kinds, cfg.rules)]
    for row in rows:
        baseline = row["arm"] == "full"
        row.update(divisor=1 if baseline else 4, trial=0 if baseline else 17,
                   n=460, columns=6, d=6, q=13, c=3, suite="tiny", dataset="tiny",
                   split="a", row_key="b", acc=.5, auc=.7, logloss=.5)
    frame = pd.DataFrame([audit(row, table.spec) for row in rows])
    report._validate(frame, cfg)
    keyed = frame.set_index("arm")
    for kind in cfg.kinds:
        assert keyed.loc[kind + "_vote_input", "score"] == keyed.loc["count", "score"]
        assert keyed.loc[kind + "_joint", "write_matmul"] > keyed.loc[kind + "_resolution", "write_matmul"]
        assert keyed.loc[kind + "_guard", "beta"] == keyed.loc[kind + "_vote", "beta"]
        assert keyed.loc[kind + "_trust_input", "score"] == keyed.loc[kind + "_guard_input", "score"]


def test_source_ablations_are_nonempty():
    table = _fixture()
    ids, _ = work._select(table, 115, 71, False)
    for kind in set(sources.KINDS) - {"base", "pair", "union"}:
        src, z, _ = sources.prepare(table, ids, 71, kind)
        assert z.shape == (128, 3) and torch.isfinite(z).all()
        assert src.design(src.order[:12]).shape[2] > 0
