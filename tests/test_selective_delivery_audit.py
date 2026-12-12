"""A800: python -m pytest tests/test_selective_delivery_audit.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_selective_delivery import _candidates, _crosscheck, _summary, _tables


def _frame() -> pd.DataFrame:
    rows = []
    for split, duration in (("s1", 111.), ("s2", 90.), ("s3", 20.)):
        for pt, k, ms in [("dual25", 5000, duration), ("p25", 5000, 47.), ("p50", 10000, 105.),
                          ("p70", 14000, 117.), ("full", 20000, 200.)]:
            rows.append(dict(
                suite="tabarena", family="f", dataset="a", split=split, strict_source=True, row_key=split,
                n=20000, d=14, q=10000, c=2, trial=17, rep=0, point=pt, slots=k, cold_ms=ms,
                auc=.71 if pt == "dual25" else .72, acc=.7, logloss=.49, brier=.3, ece=.1, assigned="h",
            ))
    return pd.DataFrame(rows)


def test_rules_and_coverage() -> None:
    frame = _frame()
    rows = _candidates(frame, 17)
    assert len(rows) == 12
    one = rows[rows.split == "s1"].set_index("rule")
    assert one.at["near", "control"] == "p70"
    assert one.at["no_slower", "control"] == "p50"
    summary = _summary(_tables(rows), 20).set_index("rule")
    assert summary.at["near", "units"] == 0 and summary.at["near", "matched_splits"] == 1
    assert summary.at["no_slower", "matched_splits"] == 2
    assert summary.at["same_k", "units"] == 1
    assert np.isclose(summary.at["same_k", "d_auc"], -1.)
    assert summary.at["closest", "matched_splits"] == 3


def test_no_use_of_accuracy_in_matching() -> None:
    frame = _frame()
    orig = _candidates(frame, 17)
    frame["auc"] = np.linspace(0., 1., len(frame))
    assert _candidates(frame, 17).control.equals(orig.control)


def test_common_folds_and_family_denominator() -> None:
    first = _frame()
    second = first.assign(suite="talent", dataset="b")
    second.loc[second.point == "dual25", "cold_ms"] = 105.
    data = _summary(_tables(_candidates(pd.concat([first, second], ignore_index=True), 17)), 20)
    coverage = data[data.rule == "near"].set_index("scope")
    assert coverage.at["talent", "units"] == 1 and coverage.at["tabarena", "units"] == 0
    assert coverage.at["strict_source", "units"] == 0 and coverage.at["strict_source", "eligible"] == 1
    assert coverage.at["strict_source", "matched_splits"] == 4


def test_intervention_identity_and_numerical_sensitivity() -> None:
    raw = _frame()
    ref = raw[raw.point.isin(["dual25", "full"])].copy()
    ref["strategy"] = ref.point.map({"full": "dense", "dual25": "sample_dual"})
    ref = ref.assign(active_sha="h", profile="1/4")
    ref.loc[ref.point == "full", "profile"] = "all"
    ref.loc[ref.split == "s2", "auc"] += 1.e-6
    diffs = _crosscheck(raw, ref)
    assert len(diffs) == 6
    assert np.isclose(diffs.gap_auc.max(), 1.e-6)
    ref.loc[ref.point == "dual25", "active_sha"] = "wrong"
    with pytest.raises(ValueError, match="row selection"):
        _crosscheck(raw, ref)
