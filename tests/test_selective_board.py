"""A800: python -m pytest tests/test_selective_board.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from assemble_selective_board import _audit, _budget, _reference, _compare, COST
from audit_selective_tail import _export


def _sample() -> pd.DataFrame:
    rows = []
    for split, n in enumerate([20000, 20001]):
        for point, k, seeds, cost in (("full", n, [17], 30), ("dual25", (n + 3) // 4, [17, 71], 10)):
            for trial in seeds:
                rows.append(dict(suite="s", dataset="d", split=split, trial=trial, point=point, row_key=str(split),
                                 n=n, d=3, c=2, q=400 + split, slots=k, auc=.8 - (k != n) * (trial == 17) * .01,
                                 logloss=.45, acc=.67, brier=.1, ece=.03, cold_ms=cost, fit_ms=2,
                                 predict_ms=cost - 2, peak_mib=100))
    return pd.DataFrame(rows)


def test_observed_draw_ledger():
    obs = _sample()
    out = _audit(obs, _export(obs))
    slim = out[out.point == "dual25"]
    assert len(out) == len(obs) and slim.k.tolist() == [5000, 5000, 5001, 5001]
    assert slim.d_auc.mean() == pytest.approx(-.5)
    assert slim.hurt02.mean() == .5 and slim.hurt05.mean() == .5
    assert np.exp(slim.log_speed_cold_ms.mean()) == pytest.approx(3.)
    assert _budget(pd.Series(["stock", "fullunion", "p55", "bareroot25"])).tolist() == [100, 100, 55, 25]


@pytest.mark.parametrize("key", [*COST, "query_pairs", "support_pairs", "support_states", "query_states", "slots"])
def test_reject_mismatched_ledger(key):
    rows = _sample()
    draws = _export(rows)
    draws.loc[draws.index[0], key] = 999.
    with pytest.raises(ValueError):
        _audit(rows, draws)


def test_incomplete_folds_drop_contrast_not_denominator():
    obs = _sample()
    z = _audit(obs, _export(obs))
    first = dict(band="long", suite="s", dataset="d", point="dual25", reference="full", precision="amp", trial=17,
                 n=20000.5, q=400.5, auc=.795, logloss=.45, splits=2, d_auc=-.5,
                 d_logloss=0., log_speed_cold_ms=np.log(3.), log_speed_peak_mib=0.)
    tail = dict(**first, hurt02=.5, hurt05=.5, swing=1., low=-1., high=0.)
    acc = pd.DataFrame([
        dict(band="long", suite="s", dataset="d", point="dual25", rule=rule, total=2, matched=matched,
             complete=matched == 2, d_auc=1., d_logloss=-.01, log_speed=0., fraction=.5)
        for rule, matched in [("same_k", 2), ("near", 1), ("no_slower", 2)]
    ])
    row = _compare(z, pd.DataFrame([first]), pd.DataFrame([tail]), acc).iloc[0]
    assert row.near_matched == 1 and pd.isna(row.near_d_auc) and row.same_k_d_auc == 1.
    assert row.support_states == 12 * 5000.5
    assert row.query_pairs == 6 * (5000 * 400 + 5001 * 401)
    assert row.support_pairs == 6 * (5000**2 + 5001**2)


def test_matched_readouts_never_use_quarter_controls_for_half():
    assert _reference("barepairvariance25") == ("barepairlate25", "fullpair")
    assert _reference("combovariance50") == ("combolate50", "")
    assert _reference("bareunionresolve25") == ("bareunionlate25", "fullunion")
    assert _reference("subset25") == ("", "")
    with pytest.raises(ValueError):
        _budget(pd.Series(["invalid"]))
