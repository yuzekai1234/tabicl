"""A800: python -m pytest tests/test_selective_screen.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_context as work
from _selective_flop_audit import audit
import _selective_screen as screen
import study_selective_screen as entry
from test_selective_flop_context import _fixture


# ---- Audit choice and direct calibration must both exclude held labels
def test_simplest_model_and_evidence_preference():
    n = 88
    labels = torch.arange(n) % 2
    pop = torch.tensor([240, 80])
    logits = torch.zeros(n, 2, 4)
    review = screen._review(logits, labels, pop)
    assert screen._pick(review, "one").tolist() == [1., 0., 0., 0.]
    logits[torch.arange(n), labels, 3] = 4.
    review = screen._review(logits, labels, pop)
    for choice in ("zero", "one", "two", "soft", "stable"):
        weights = screen._pick(review, choice)
        assert weights.sum().item() == pytest.approx(1.)
        assert weights.argmax() == 3
    with pytest.raises(ValueError):
        screen._pick(review, "unknown")


def test_double_mask_and_tally():
    table = _fixture()
    table.x.round_().clamp_(-1., 1.)
    ids, _ = work._select(table, 115, 17, False)
    with entry._session():
        src, scores, old = screen.poly.sources.prepare(table, ids, 17, "sparse")
        keep = src.order.tensor_split(2)[1]
        table.y[ids[keep]] = (table.y[ids[keep]] + 1.) % 3
        other, new, charges = screen.poly.sources.prepare(table, ids, 17, "sparse")
        torch.testing.assert_close(src.allocation[1], other.allocation[1])
        torch.testing.assert_close(src.audit_stats[1], other.audit_stats[1])
        torch.testing.assert_close(scores[keep], new[keep])
        assert old["total"]["matmul"] == charges["total"]["matmul"]
        assert src.allocation.shape == (3, 4)
        info = src.counts()
        assert sum(info[f"select_{x}_2"] for x in screen.NAMES) == pytest.approx(1.)
        full, _ = work.full(table)
        raw = list(work.draw(table, full, 115, 17, ["union", "screen"], ["resolution", "guard"]))
        out = {}
        for row in raw:
            row.update(n=460, q=13, columns=6, c=3, divisor=4)
            out[row["arm"]] = audit(row, table.spec)
        first, second = out["union_resolution"], out["screen_resolution"]
        assert first["assigned"] == second["assigned"]
        assert first["calibrate_matmul"] < second["calibrate_matmul"]
        assert first["support_states"] == second["support_states"] == 1380
