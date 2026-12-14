"""Reconcile compressed ledgers against actual support and probe identities."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest


def test_only_demonstrably_empty_folds_are_restored(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import summarize_selective_path as audit

    monkeypatch.setattr(audit, "RESULTS", tmp_path)
    folder = tmp_path / "a160_example"
    folder.mkdir()
    path = folder / "trace_00.jsonl"
    key = dict(dataset="example", split=0, profile="1/4", trial=34, strategy="guided_raw", indices="abc")
    costs = pd.DataFrame([dict(key, calibration_updates=0)])
    raw = dict(key, probes=0, fold=hashlib.sha256(b"").hexdigest())
    path.write_text(json.dumps(raw))
    assert audit._restore_probe_free_identity(costs, "st160_example", "guided").fold.tolist() == [raw["fold"]]
    with pytest.raises(ValueError, match="updates"):
        audit._restore_probe_free_identity(costs.assign(calibration_updates=1), "st160_example", "guided")
    for override in ({"fold": "other"}, {"indices": "other"}, {"probes": 23}):
        path.write_text(json.dumps(raw | override))
        with pytest.raises(ValueError):
            audit._restore_probe_free_identity(costs, "st160_example", "guided")
