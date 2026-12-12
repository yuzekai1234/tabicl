"""A800: python -m pytest tests/test_selective_retiming.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_selective_retiming import ERROR, FULL, QUARTER, _failed, _manifests, _pair, _speed


def test_only_wrapper_may_change():
    a = dict(args=dict(name="a", seed=17), hashes={"reader.py": "11"})
    b = dict(args=dict(name="b", seed=17, shard=7),
             hashes={"reader.py": "11", "scripts/study_selective_bound.py": "88", "src/_sdpa_batch.py": "99"})
    _manifests(a, b)
    with pytest.raises(ValueError):
        _manifests(a, b | {"args": {"seed": 73}})
    b["hashes"]["reader.py"] = "33"
    with pytest.raises(ValueError):
        _manifests(a, b)


def test_validate_failures_and_order():
    base = dict(
        suite="talent", dataset="accelerometer", split="0", row_key="key", precision="amp", sample_seed=17,
        seed=42, n=50000, d=14, q=29, classes=3, family="unit", strict_source=True, tail_count=0, rep=-1,
        method="fixed", views=1, actual_views=1, k=12500, support_slots=12500, contexts=1, probes=0,
        selection_sha="a", auc=.7, logloss=.5, acc=.6, brier=.2, ece=.02, tail_logloss=float("nan"),
    )
    full = pd.DataFrame([dict(**base, point=p, cold_ms=m) for p, m in ((FULL, 900.), (QUARTER, 500.), ("other", 600.))])
    errors = full.iloc[-1:].assign(error=ERROR)
    _failed(errors, 1)
    _failed(errors.iloc[:0].assign(error=float("nan")), 0)
    with pytest.raises(ValueError):
        _failed(errors.assign(error="OOM"), 1)
    with pytest.raises(ValueError):
        _failed(errors.assign(rep=0), 1)
    old = full.iloc[:2].copy()
    old.loc[0, "cold_ms"] = 400.
    pairs = _pair(old, full, errors)
    _, s = _speed(pairs)
    assert s.sign_flips.item() == 1 and s.speed.item() == pytest.approx(1.8)
    with pytest.raises(ValueError):
        _pair(old, full.assign(selection_sha="b"), errors)
    with pytest.raises(ValueError):
        _pair(old, full, errors.iloc[:0])
