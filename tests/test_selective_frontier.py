"""A800: python -m pytest tests/test_selective_frontier.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_context as work
import _selective_flop_audit as audit
import study_selective_frontier as comparison
from test_selective_flop_context import _fixture


def test_exact_receiver_scatter():
    delta = torch.randn(1, 21, 31)
    ids = torch.tensor([14, 5, 27, 6, 7, 20])
    full, bill = comparison._restore(delta, ids, 28)
    torch.testing.assert_close(full[:, ids], delta[:, :6])
    torch.testing.assert_close(full[:, 28:], delta[:, 6:])
    full[:, ids] = 0.
    assert not full[:, :28].any()
    assert bill["total"]["scalar"] == 22 * 31


def test_stronger_dense_baseline_and_shared_endpoints():
    table = _fixture()
    table.x.round_().clamp_(-1., 1.)
    table.query.round_().clamp_(-1., 1.)

    def metrics(z):
        p = z.softmax(1)
        return dict(auc=float(p[:, 1].mean()), logloss=float(-p[:, 2].log().mean()), acc=float(p[:, 0].mean()))

    table.metrics = metrics
    with comparison._session():
        dense, base = work.full(table)
        rows = list(work.draw(table, dense, 115, 17, ["fourth", "sparse"], ["resolution"]))
    result = {}
    for row in rows:
        row.update(n=460, columns=6, q=13, divisor=4, c=3)
        result[row["arm"]] = audit.audit(row, table.spec)
    for kind in ("fourth", "sparse"):
        u, v, w = [result[kind + suffix] for suffix in ("_resolution", "_late", "_full")]
        assert u["assigned"] == v["assigned"] == rows[1]["assigned"]
        assert u["aux_matmul"] == w["aux_matmul"] > v["aux_matmul"]
        assert u["support_states"] == 1380 and w["support_states"] == 5520
        assert w["assigned"] == base["assigned"]
        assert w["original_logit_0_auc"] == pytest.approx(base["auc"])
        assert u["logit_100_auc"] == v["logit_100_auc"] == w["logit_100_auc"]
        assert u["logit_0_auc"] == result[kind + "_resolution_input"]["auc"]
        assert v["logit_0_auc"] == result["count"]["auc"]
        for arm in (u, v, w):
            assert arm["logit_25_auc"] == pytest.approx(arm["auc"])
            assert arm["prob_100_logloss"] == pytest.approx(arm["logit_100_logloss"])
