"""A800: python -m pytest tests/test_selective_polynomial.py."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_flop_context as work
from _selective_flop_audit import audit
import study_selective_polynomial as poly
from test_selective_flop_context import _fixture


# ---- Check all fold masks when U supervision coexists with K votes
def test_held_labels_excluded_and_inputs_reproducible():
    table = _fixture()
    table.x.round_().clamp_(-1., 1.)
    table.query.round_().clamp_(-1., 1.)
    ids, _ = work._select(table, 115, 71, False)
    with poly._session():
        src, scores, charges = poly.sources.prepare(table, ids, 71, "both")
        held, _ = src.order.tensor_split(2)
        table.y[ids[held]] = (table.y[ids[held]] + 1.) % table.c
        new, other, after = poly.sources.prepare(table, ids, 71, "both")
        torch.testing.assert_close(scores[held], other[held])
        assert src.counts() == new.counts()
        assert charges["total"]["matmul"] == after["total"]["matmul"]
        assert src.counts()["terms_3"] and src.counts()["orbit_fields"]
    assert poly.sources.Source is poly.PARENT


def test_single_active_context_and_dose():
    table = _fixture()
    table.x.round_().clamp_(-1., 1.)
    table.query.round_().clamp_(-1., 1.)
    dense, _ = work.full(table)
    with poly._session():
        rows = list(work.draw(table, dense, 115, 17, ["union", "fourth", "few", "orbit"], ["resolution", "guard"]))
    for row in rows:
        row.update(n=460, q=13, columns=6, c=3, divisor=4)
        check = audit(row, table.spec)
        if row["arm"].startswith("few_"):
            assert check["poly_rows"] == 87
        if row["arm"] == "fourth_guard":
            assert check["poly_rows"] == 345
            assert check["terms_2"] > 0
            assert check["support_states"] == 12 * 115
