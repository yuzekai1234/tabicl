"""A800: python -m pytest tests/test_selective_dense_audit.py."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_selective_dense_reader import _partition


def test_full_charge():
    row = dict(
        n=4099, q=317, k=1025, counts=[1025, 1025, 1025, 1024],
        geometry=3 * 4099, rows=4099 + 4 * 317, parts=[k * 64 for k in "abcd"],
        selected="d" * 64, repeats=True,
    )
    visit = _partition(row)
    assert visit["total_pairs"] == 12 * 4099 * (4099 + 317)
    assert visit["outer_fit"] == 3 * 4099
    assert visit["outer_rows"] == 4099 + 4 * 317
    for change in [dict(counts=[1025] * 4), dict(rows=4099), dict(k=1024), dict(parts=["e" * 64] * 4)]:
        with pytest.raises(ValueError):
            _partition(row | change)
