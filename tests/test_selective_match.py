"""Timing selection for single-context comparisons must be score-blind."""

import importlib
from pathlib import Path

import pandas as pd
import pytest


def _data() -> pd.DataFrame:
    result = []
    for tag, slots, ms in (
        ("t1_sample_first", 50, 7), ("t1_sample_first", 75, 9),
        ("t1_sample_first", 90, 12), ("t1_dense_first", 100, 15),
        ("t1_sample_amp", 80, 10), ("t2_retain_value_soft_first", 90, 10),
    ):
        groups = 1 if tag.startswith("t1_") else 2
        result.append(dict(
            suite="longdev", dataset="a", split="0", row_key="r", precision="amp", sample_seed=44, seed=42,
            n=100, q=16, k=slots // groups if slots < 100 else 0, contexts=groups, actual_views=1, method=tag,
            point=f"{tag}/1/f{slots}", cold_ms=ms, repeat_ms=ms, support_slots=slots, slots=slots / 100,
            auc=.8 - ms / 100., logloss=.5, tail_logloss=.7, acc=.6,
        ))
    return pd.DataFrame(result)


def test_matching_does_not_use_scores_or_match_a_different_dtype(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    match = importlib.import_module("match_selective_scale")
    raw = _data()
    pairs = match._match(raw)
    changed = match._match(raw.assign(auc=1 - raw.auc, logloss=4, tail_logloss=0.))
    assert pairs.reference.equals(changed.reference)
    near = pairs[pairs.rule == "within_10pct"]
    assert not near.matched.any()
    assert set(pairs.loc[pairs.rule == "affordable", "reference"]) == {"t1_sample_first/1/f75"}
    assert set(pairs.loc[pairs.rule == "same_slots", "reference"]) == {"t1_sample_first/1/f90"}
    _, summary = match._summarize(pairs)
    assert summary.loc[summary.rule == "same_slots", "speed"].iloc[0] == pytest.approx(1.2)
    assert summary.loc[summary.rule == "affordable", "d_auc"].iloc[0] == pytest.approx(-1.)
    raw2 = raw.assign(split="1", cold_ms=raw.cold_ms.where(raw.contexts == 1, 4))
    _, summary = match._summarize(match._match(pd.concat([raw, raw2], ignore_index=True)))
    cold = summary[(summary.rule == "affordable") & (summary.metric == "cold_ms")].iloc[0]
    assert cold.hits == 1 and cold.matched == 0 and cold.datasets == 1 and cold.total == 2
