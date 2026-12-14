"""Verify cross-table input signatures on A800.

    python -m pytest -q tests/test_rars_regression_overlap.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_rars_reg_overlap import _signatures


def test_order_types_duplicates_and_missing_values():
    rows = pd.DataFrame({"a": [0., np.nan, np.nan], "b": pd.Categorical(["q", "m", "m"]),
                         "c": [2, 4, 4], "d": ["a", None, None]})
    other = rows.copy().iloc[:2].reset_index(drop=True)
    other.loc[0, "a"] = -0.
    different = other[["d", "c", "b", "a"]]
    assert len(_signatures(rows, False)) == 2
    assert _signatures(rows, False) == _signatures(other, False)
    assert _signatures(rows, False).isdisjoint(_signatures(different, False))
    assert _signatures(rows, True) == _signatures(different, True)
    assert _signatures(rows, True).isdisjoint(_signatures(rows.astype({"c": str}), True))


def test_relaxed_signature_rounds_and_ignores_order_only():
    left = pd.DataFrame({"a": [1.1], "b": [12.]})
    right = left.astype("float32")[["b", "a"]]
    assert _signatures(left, False) != _signatures(right, False)
    assert _signatures(left, True) == _signatures(right, True)
    assert _signatures(left, True) != _signatures(right + 1, True)
    assert _signatures(pd.DataFrame({"cat": ["a", "b"]}), False) != _signatures(left, False)
