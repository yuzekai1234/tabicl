"""A800: python -m pytest tests/test_selective_delivery.py."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_delivery as study
from measure_selective_delivery import _collapse, _matched, _nearest, _pairs, _validate
import summarize_selective_scale as report


def _config() -> argparse.Namespace:
    return argparse.Namespace(seed=42, seeds=[17, 71], repeats=3, ckpt=study.scale.OFFICIAL, target=8192,
                              points=["full", "stock", "fullblend", "p65", "dual25", "bareresolution25", "late25"])


def _frame() -> pd.DataFrame:
    rows = []
    for rep, trial, index, name in study._schedule(_config(), "table", "0"):
        _, percent = study._parse(name)
        k = percent * 4
        ms = 50. if name == "p65" else 100. if k == 400 else 52.
        visits = dict(calls=[1] * 12, summary=[0] * 12, support=[k] * 12, query=[8] * 12,
                      pairs=[k * k] * 12, query_pairs=[8 * k] * 12)
        rows.append(dict(
            suite="cpu", family="f", dataset="table", split="0", strict_source=True, row_key="x",
            point=name, trial=trial, position=index, rep=rep, n=400, d=4, q=8, c=2, slots=k,
            trace=json.dumps(visits) if rep < 0 else "", error=np.nan, assigned=str(trial),
            fit_ms=1., predict_ms=ms - 1, cold_ms=ms if trial == 17 else 2 * ms, peak_mib=16., cache_mib=0.,
            auc=.78 if trial == 17 else .74, logloss=.5, acc=.76, brier=.24, ece=.04,
            tail_count=0, tail_logloss=np.nan,
        ))
    return pd.DataFrame(rows)


def test_repetition_and_metric_weights() -> None:
    data, cfg = _frame(), _config()
    _validate(data, cfg)
    observations = _collapse(data, 17)
    matched = _matched(observations, 17)
    assert matched.control.eq("p65").all() and matched.matched.eq(1).all()
    pairs = _pairs(observations, cfg)
    table = report._tables(pairs)
    summary = report._summarize(table, 50)
    comparison = summary[(summary.point == "dual25") & (summary.reference == "full")].iloc[0]
    assert np.isclose(comparison.d_auc, -2.)
    assert np.isclose(comparison.speed_cold_ms, 100. / 52.)
    assert comparison.units == 1


def test_time_match_uses_only_ms() -> None:
    frame = pd.DataFrame(dict(cold_ms=[80., 100., 130.], auc=[1., .2, .6]))
    assert _nearest(99., frame) == 1
    assert _nearest(110., frame) == 1
    assert _nearest(111., frame) is None
    assert _nearest(240., frame) is None


@pytest.mark.parametrize("variant", ["missing", "different_ids", "duplicate", "wrong_budget", "trace"])
def test_reject_unbalanced_records(variant: str) -> None:
    data = _frame()
    if variant == "missing":
        data = data.iloc[1:]
    if variant == "different_ids":
        data.loc[data.point == "late25", "assigned"] = "other"
    if variant == "duplicate":
        data = pd.concat([data, data])
    if variant == "wrong_budget":
        data.loc[0, "slots"] = 200
    if variant == "trace":
        data.loc[0, "trace"] = "{}"
    with pytest.raises(ValueError):
        _validate(data, _config())


def test_build_registered_candidates_without_loading_weights() -> None:
    cfg = _config()
    for point in [*cfg.points, "subset25", "barepairresolve25", "resolution50"]:
        est = study._estimator(cfg, point, 32000, 913)
        assert est is not None
    for tag in ("unionresolve", "bareunionlate", "momentresolve", "baremomentresolve"):
        est = study._estimator(cfg, tag + "25", 32000, 913)
        assert est.moments and est.keys == ("union" in tag)
        assert est.columns == (not tag.startswith("bare"))
        assert (est.row_gain == 0.) == tag.endswith("late")
    with pytest.raises(ValueError):
        study._parse("only100")
    with pytest.raises(ValueError):
        study._parse("p0")


def test_registered_walk_and_full_control() -> None:
    cfg = _config()
    for pt in ("barewalk25", "bareunionroot25", "bareunionpolar50", "fullunion"):
        model = study._estimator(cfg, pt, 8000, 17)
        assert model.moments == model.keys == ("union" in pt)
        assert model.columns is False
        assert model.active_rows == int(80 * study._parse(pt)[1])
        if pt != "fullunion":
            assert model.rule in study.extra.walk.VARIANTS
        else:
            assert isinstance(model, study._FullEvidence) and model.row_gain == 0.


def test_full_control_must_fit_the_same_quarter_seed() -> None:
    cfg = _config()
    cfg.points.append("fullunion")
    df = _frame()
    extra = df[df.point == "dual25"].assign(point="fullunion", slots=400)
    extra.loc[extra.rep.eq(-1), "trace"] = df[(df.point == "full") & df.rep.eq(-1)].trace.iloc[0]
    combined = pd.concat([df, extra], ignore_index=True)
    for rep, trial, index, name in study._schedule(cfg, "table", "0"):
        mask = combined.point.eq(name) & combined.rep.eq(rep) & combined.trial.eq(trial)
        combined.loc[mask, "position"] = index
    _validate(combined, cfg)
    combined.loc[combined.point == "fullunion", "assigned"] = "bad"
    with pytest.raises(ValueError, match="Active IDs"):
        _validate(combined, cfg)


def test_compact_ordering_has_the_right_channels() -> None:
    for tag in study.ORDERED:
        model = study._estimator(_config(), tag + "25", 52000, 17)
        assert model.sorted_only and not model.columns
        assert model.keys == tag.startswith("fast")
        assert model.moments == (not tag.startswith("rank"))
        assert (model.row_gain == 0.) == tag.endswith("late")
