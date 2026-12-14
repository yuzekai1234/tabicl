"""A800: python -m pytest tests/test_selective_tail.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_selective_tail import _export, _summarize, _tables


def _sample() -> pd.DataFrame:
    rows = []
    for dataset, folds in [("x", [(-.2, -.6), (-.7, -.8)]), ("y", [(2., 2.)])]:
        for split, deltas in enumerate(folds):
            for trial, score in zip([17, 71], deltas):
                rows.append(dict(
                    suite="uci", dataset=dataset, strict_source=True, family=dataset, band="long",
                    split=split, trial=trial, point="only25", reference="full",
                    d_auc=score, d_logloss=-score / 10., log_speed_cold_ms=np.log(2.),
                ))
    return pd.DataFrame(rows)


def test_two_denominators_and_sensitivity() -> None:
    tables = _tables(_sample(), [17, 71])
    summary = _summarize(tables).iloc[0]
    assert summary.units == 2 and summary.max_ll_dataset == "x" and summary.drop_best == "y"
    assert summary.hurt02 == .375 and summary.all_hurt05 == .25 and summary.better_both == 1
    assert summary.d_auc_drop_best == pytest.approx(-.575)
    assert summary.d_auc == pytest.approx(.7125) and summary.d_logloss_drop_best == pytest.approx(.0575)
    assert summary.speed == pytest.approx(2.)


def test_sources_collapse_before_removing_a_unit() -> None:
    rows = _sample()
    shared = rows.assign(suite="talent", family="joined")
    single = rows[rows.dataset == "x"].assign(suite="tabarena")
    out = _summarize(_tables(pd.concat([shared, single]), [17, 71])).set_index("scope")
    assert out.at["strict_source", "units"] == 2
    assert out.at["strict_source", "drop_best"] == "joined"
    assert np.isnan(out.at["tabarena", "d_auc_drop_best"])


def test_reject_bad_sampling_and_unpaired_times() -> None:
    rows = _sample()
    with pytest.raises(ValueError):
        _tables(rows.iloc[:-1], [17, 71])
    rows.at[1, "log_speed_cold_ms"] = 10.
    with pytest.raises(ValueError):
        _tables(rows, [17, 71])


def test_only_real_timed_rows_and_int64_pairs() -> None:
    obs = _sample().assign(n=640000, q=200000, slots=160000, d=13, c=3, auc=.7, logloss=.4, acc=.65,
                           brier=.3, ece=.09, cold_ms=15000, fit_ms=5000, predict_ms=10000, peak_mib=1000)
    saved = _export(obs)
    assert saved[(saved.trial == 71)].cold_ms.isna().all()
    assert saved[(saved.trial == 17)].cold_ms.eq(15000).all()
    assert saved.query_pairs.eq(384000000000).all()
    assert saved.support_pairs.eq(307200000000).all()
