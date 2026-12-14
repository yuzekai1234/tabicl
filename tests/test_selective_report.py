"""Check weighting, matched-budget coverage and signed deltas without opening a task."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_selective_transfer as report


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two correlated tasks, a three-fold task and a task outside the source sensitivity."""
    wall, pairs = [], []
    for name, suite, folds, family, value in [
        ("a", "talent", 1, "linked", -.1), ("b", "talent", 1, "linked", -.3),
        ("c", "tabarena", 3, "fresh", .5), ("d", "talent", 1, "omit", -.8),
    ]:
        for i in range(folds):
            policy = dict(suite=suite, dataset=name, split=str(i), row_key=name + str(i))
            for profile, label, k in (("1/4", "f25", 5000), ("1/2", "f50", 10000), ("1/8", "bp1250", 2500)):
                for seed in (11, 22):
                    delta = value + (.02 if seed == 11 else -.02)
                    fields = dict(
                        **policy, family=family, strict_source=family != "omit", n=20000, q=5000, d=3, classes=2,
                        sample_seed=seed, slots=k / 20000, k=k, active_sha=name + label + str(seed), point="dual",
                        profile=profile, single_states=.4, single_pairs=.1, updates=12*k, query_updates=60000,
                        summaries=0, auc=.85 + .01 * delta, ref_auc=.85, logloss=.32, ref_logloss=.33,
                        d_auc=delta, d_logloss=-.01, d_acc=.1, d_ece=.02, d_brier=.03, d_tail_logloss=np.nan,
                    )
                    for ref in ("dense", *report.REFERENCES):
                        pairs.append(dict(**fields, reference=ref))
                for method, t in (("a1_sample_codespaired_4096_first", 80. if name == "b" else 50.),
                                  ("t1_codessample_first", 50.)):
                    wall.append(dict(
                        **policy, precision="amp", seed=42, sample_seed=11, contexts=1, actual_views=1,
                        point=method + "/1/" + label, k=k, method=method, fit_ms=10., predict_ms=t-10., cold_ms=t,
                        repeat_ms=12., peak_mib=100., n=20000, q=5000, support_slots=k, slots=k / 20000,
                        acc=.8, auc=.85, logloss=.32, tail_logloss=np.nan,
                    ))
            for method in ("dense", "t1_codes_first"):
                wall.append(dict(
                    **policy, precision="amp", seed=42, sample_seed=11, contexts=1, actual_views=1,
                    point=method + "/1/0", k=0, method=method, fit_ms=10., predict_ms=90., cold_ms=100.,
                    repeat_ms=12., peak_mib=100., n=20000, q=5000, support_slots=20000, slots=1.,
                    acc=.8, auc=.85 if method != "dense" else .84, logloss=.33, tail_logloss=np.nan,
                ))
    return pd.DataFrame(pairs), pd.DataFrame(wall)


def test_coverage_and_folds():
    pairs, timing = _inputs()
    tables = report._join(report._causal(pairs), report._wall(timing))
    summary = report._summaries(tables, 300)
    rows = summary[summary.profile == "1/4"].set_index("scope")
    assert rows.loc["talent", "d_auc"] == pytest.approx(-.4)
    assert rows.loc["tabarena", "d_auc"] == pytest.approx(.5)
    assert rows.loc["strict_source", "d_auc"] == pytest.approx(.15)
    assert rows.loc["strict_source", "d_auc_stock"] == pytest.approx(1.15)
    assert rows.loc["strict_source", "units"] == 2
    assert rows.loc["strict_source", "within_10pct_units"] == 1
    assert rows.loc["strict_source", "same_slots_units"] == 2
    assert rows.loc["strict_source", "speed_full"] == pytest.approx((2 * np.sqrt(2 * 1.25)) ** .5)
    assert tables.loc[tables.dataset == "c", "splits"].eq(3).all()


def test_reject_missing_or_changed_task():
    pairs, timing = _inputs()
    with pytest.raises(ValueError, match="controls"):
        report._causal(pairs[pairs.reference != "delta"])
    with pytest.raises(ValueError, match="Missing"):
        report._wall(timing.iloc[1:])
    timing["row_key"] = timing.row_key + "_different"
    with pytest.raises(ValueError, match="paired timings"):
        report._join(report._causal(pairs), report._wall(timing))
