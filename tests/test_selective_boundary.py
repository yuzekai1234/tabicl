"""A800: python -m pytest tests/test_selective_boundary.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import study_selective_boundary as study


def test_budget_and_signature():
    rows = pd.DataFrame([
        dict(suite="a", dataset="x", split="r0f1", row_key="r", precision="amp", sample_seed=17, seed=42,
             point=point, n=5001, contexts=1, probes=0, selection_sha="a" * 64,
             support_slots=5001 if point == study.PLUS else 1251)
        for point in [study.QUARTER, study.LATE, study.CUT, study.PLUS, study.COUNT]
    ])
    study._audit(rows)
    with pytest.raises(ValueError):
        study._audit(rows.iloc[:-1])
    with pytest.raises(ValueError):
        study._audit(rows.assign(support_slots=1251))
    rows.loc[2, "selection_sha"] = "b" * 64
    with pytest.raises(ValueError):
        study._audit(rows)


def test_remove_known_development_task_only():
    catalog = pd.DataFrame([
        dict(suite="talent", dataset="x", dev_link=True),
        dict(suite="tabarena", dataset="x", dev_link=False),
    ])
    data = pd.concat([catalog.iloc[:, :2]] * 4, ignore_index=True)
    kept, recorded = study._exclude(data, catalog)
    assert len(kept) == 4 and kept.suite.eq("tabarena").all()
    assert len(recorded) == 2
    with pytest.raises(ValueError):
        study._exclude(data, catalog.iloc[:1])
