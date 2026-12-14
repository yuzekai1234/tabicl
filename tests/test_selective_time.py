"""Regression tests for predeclared time budgets and matching without scores."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---- Load the independent result script without adding scripts/ to sys.path.
_path = Path(__file__).parents[1] / "scripts" / "summarize_selective_time.py"
_spec = importlib.util.spec_from_file_location("summarize_selective_time", _path)
timing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timing)


def _grid() -> pd.DataFrame:
    rows = []
    for name, v, k, ms, auc in (
        ("dense", 1, 0, 10, 0.90), ("dense", 2, 0, 20, 0.93),
        ("dense", 3, 0, 32, 0.91), ("dense", 4, 0, 40, 0.95),
        ("compact", 4, 4096, 5, 0.86), ("compact", 4, 8192, 19, 0.92),
        ("compact", 4, 16384, 33, 0.93), ("reader", 4, 8192, 59, 0.941),
    ):
        for r in range(3):
            rows.append(dict(
                dataset="toy", split=0, n=32768, d=10, q=100, k=k, method=name, rep=r, views=v, actual_views=v,
                point=f"{name}/{v}/{k}", cold_ms=ms + (r-1), repeat_ms=ms, fit_ms=1, predict_ms=ms-1,
                peak_mib=200, cache_mib=0, error=None, auc=auc, logloss=1-auc, acc=auc-0.1,
            ))
    return pd.DataFrame(rows)


def test_time_matching_ignores_quality_and_preserves_unmatched_requests():
    raw = _grid()
    df = timing._validate(raw, raw.point.unique(), 3).assign(precision="fp32")
    pairs = timing._match(df)
    strict = pairs[pairs.comparison == "affordable_dense"].set_index("request")
    assert not strict.loc["compact/4/4096", "matched"]
    assert strict.loc["compact/4/8192", "reference_point"] == "dense/1/0"
    assert strict.loc["compact/4/16384", "reference_point"] == "dense/3/0"
    near = pairs[pairs.comparison == "within_10pct"].set_index("request")
    assert near.loc["compact/4/8192", "reference_point"] == "dense/2/0"
    assert near.loc["compact/4/8192", "d_auc"] == pytest.approx(-1)
    reverse = pairs[pairs.comparison == "affordable_k"].set_index("request")
    assert reverse.loc["compact/4/at_dense_2", "candidate_point"] == "compact/4/8192"
    assert not reverse.loc["reader/4/at_dense_4", "matched"]
    changed = timing._match(df.assign(auc=1-df.auc, logloss=10-df.logloss, acc=0))
    selectors = ["request", "reference_point", "candidate_point", "matched"]
    pd.testing.assert_frame_equal(pairs[selectors], changed[selectors])
    summary = timing._summarize(pairs, 1000)
    assert (summary.matched == 0).sum() == (~pairs.matched).sum()


@pytest.mark.parametrize("failure", ["missing", "duplicate", "nan", "error", "shape", "policy"])
def test_time_matching_rejects_incomplete_grid(failure):
    df = _grid()
    points = df.point.unique()
    if failure == "missing":
        df = df.iloc[1:]
    elif failure == "duplicate":
        df = pd.concat((df, df.iloc[:1]))
    elif failure == "nan":
        df.loc[1, "auc"] = np.nan
    elif failure == "error":
        df.loc[2, "error"] = "OOM"
    elif failure == "shape":
        df.loc[3, "n"] = 50000
    else:
        df.loc[4, "views"] = 3
    with pytest.raises(ValueError):
        timing._validate(df, points, 3)

def test_partition_budget_counts_all_contexts_against_one_dense_view():
    raw = _grid()
    raw["contexts"] = raw.views
    raw["support_slots"] = np.where(raw.k == 0, raw.n, raw.k) * raw.contexts
    part = raw[raw.point == "compact/4/4096"].copy()
    part = part.assign(method="p4_cover_hard", point="p4_cover_hard/1/4096", views=1, actual_views=1)
    raw = pd.concat([raw, part], ignore_index=True)
    df = timing._validate(raw, raw.point.unique(), 3).assign(precision="fp32")
    matches = timing._match(df)
    pair = matches[(matches.comparison == "one_view") & (matches.request == "p4_cover_hard/1/4096")].iloc[0]
    assert pair.deep_ratio == pytest.approx(0.5)
    assert pair.speed == pytest.approx(2.)
    raw.loc[raw.method.str.startswith("p4_"), "support_slots"] = 4096
    with pytest.raises(ValueError, match="support slots"):
        timing._validate(raw, raw.point.unique(), 3)
