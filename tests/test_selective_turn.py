"""A800: python -m pytest tests/test_selective_turn.py."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import study_selective_turn as turn
from _selective_flop_audit import audit
from test_selective_flop_context import _fixture


# ---- There is one prefix and one active block per billed arm
def test_reader_equivalence_and_bill():
    table = _fixture()
    work = turn.work
    full, _ = work.full(table)
    rules = ["resolution", "turn", "ridge", "reverse"]
    with turn._session():
        rows = list(work.draw(table, full, 115, 765, ["union"], rules))
    assert work._write is turn.PREVIOUS
    assert len(rows) == 5 + 2 * len(rules)
    for row in rows:
        row.update(divisor=4, n=460, columns=6, q=13, c=3)
        info = audit(row, table.spec)
        if row["arm"].startswith("union_turn"):
            assert info["project_matmul"] == 6 * 13 * 32 * 3
            assert info["write_solve"] > 0
            assert info["assigned"] == rows[1]["assigned"]
            assert info["support_states"] == 12 * 115
