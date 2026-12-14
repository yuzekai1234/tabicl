"""A800: python -m pytest tests/test_selective_native.py (no datasets)."""

from pathlib import Path

import pandas as pd
import pytest


# ---- Validate the entire counterfactual grid using small constructed records
def _records(monkeypatch, original: bool = False) -> tuple:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_selective_native as native

    data, traces = [], []
    controls = native.ORIGINAL if original else ()
    for point in ("dense", *native.study.MODES, *controls):
        k = 32 if point in ("dense", "fullblend") else 0 if point == "shallow" else 8
        dense = point == "dense"
        row = dict(suite="test", family="a", strict_source=True, row_key="one", dataset="fake",
                   profile="full" if dense else "1/4", policy="dense" if dense else "single",
                   strategy="dense" if dense else "sample_" + point, trial=-1 if dense else 17,
                   n=32, q=11, d=4, classes=3, k=k, split="0", tail_count=0, tail_logloss=None,
                   auc=.72 if dense else .71, acc=.6, logloss=.68, brier=.1, ece=.1)
        data.append(row)
        traces.append(dict(
            **{field: row[field] for field in native.anchor.IDENTITY},
            role="shallow" if not k else "anchor", probes=0, selection=32 if dense else 8,
            indices="full" if dense else "mask", calls=[int(k > 0)] * 12, support=[k] * 12,
            query=[11 if k else 0] * 12, summary=[0] * 12, pairs=[k * k] * 12, query_pairs=[11 * k] * 12,
        ))
    rows = pd.DataFrame(data)
    rows["tail_logloss"] = float("nan")
    return native, rows, traces


def test_all_arms(monkeypatch):
    native, data, traces = _records(monkeypatch)
    raw = native._traces(data, traces)
    pairs = native._paired(raw, {"profiles": ["1/4"], "sample_seeds": [17]})
    primary = pairs[(pairs.point == "dual") & (pairs.reference == "dense")].iloc[0]
    assert primary.d_auc == pytest.approx(-1.)
    assert primary.single_pairs == pytest.approx(19 * 8 / (43 * 32))
    assert pairs[pairs.point == "shallow"].single_states.max() == 0
    assert pairs[pairs.point == "fullblend"].single_states.min() == 1
    table = native.report._tables(pairs)
    result = native.report._summarize(table, 100)
    assert len(result) == len(pairs)


def test_reject_bad_pairing(monkeypatch):
    native, data, traces = _records(monkeypatch)
    args = {"profiles": ["1/4"], "sample_seeds": [17]}
    traces[1]["indices"] = "different"
    with pytest.raises(ValueError, match="active IDs"):
        native._paired(native._traces(data, traces), args)
    traces[1]["support"][9] += 1
    with pytest.raises(ValueError, match="Layer count"):
        native._traces(data, traces)


def test_same_rows_for_original_delta(monkeypatch):
    native, data, traces = _records(monkeypatch, original=True)
    args = dict(profiles=["1/4"], sample_seeds=[17], original_delta=True)
    raw = native._traces(data, traces)
    pairs = native._paired(raw, args)
    primary = pairs[(pairs.point == "dual") & pairs.reference.isin(native.ORIGINAL)]
    assert len(primary) == 2 and primary.d_auc.eq(0.).all()
    raw.loc[raw.strategy == "sample_delta", "active_sha"] = "other"
    with pytest.raises(ValueError, match="active IDs"):
        native._paired(raw, args)
