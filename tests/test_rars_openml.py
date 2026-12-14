"""Integrity, paired metrics and table weighting for the transfer supplement."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import _rars_reg_data as reg
from audit_rars_openml import Source, _subsets
from predict_rars_continuous import digest
import report_rars_openml as report
import study_rars_openml as driver


# ---- Prediction ledger
def _fixture() -> tuple[dict, Source]:
    source = Source("clf", "fixture", 1, 10, 4, 2)
    data = {"full": np.array([[.2, .8], [.7, .3]])}
    arms = set(driver.CLASS)-{"full"}
    draws = []
    for trial in reg.SEEDS:
        prefix = f"t{trial}_"
        ids = np.array([0, 2])
        data[prefix+"ids"] = ids
        data.update({prefix+arm: data["full"].copy() for arm in arms})
        draws.append(dict(trial=trial, seed=reg.seed_for("fixture", "0", trial), weight=.60,
                          support=driver._identity(ids, 8), evidence="a"*64, view="b"*64, bills={a: 2 for a in arms}))
    meta = dict(source=asdict(source), n=8, q=2, classes=["a", "b"], label="0", full=8, draws=draws,
                input="file", code="code", hashes={k: digest(v) for k, v in data.items()})
    return dict(data, meta=np.array(json.dumps(meta))), source


@pytest.mark.parametrize("action", ["score", "receipt", "order", "weight", "seed", "zero", "probability"])
def test_validate(action: str) -> None:
    data, src = _fixture()
    meta = driver.validate(data, src, "code", "file", "0")
    draw = meta["draws"][0]
    if action == "score":
        data["t17_late"] = data["full"][::-1].copy()
    if action == "receipt":
        draw["evidence"] = "a"
    if action == "order":
        data["t17_ids"] = data["t17_ids"][::-1].copy()
        meta["hashes"]["t17_ids"] = digest(data["t17_ids"])
    if action == "weight":
        draw["weight"] = .65
    if action == "seed":
        draw["seed"] += 1
    if action == "zero":
        draw["bills"]["late"] = 0
    if action == "probability":
        data["t17_raw"][0, 0] = .9
        meta["hashes"]["t17_raw"] = digest(data["t17_raw"])
    data["meta"] = np.array(json.dumps(meta))
    with pytest.raises(ValueError):
        driver.validate(data, src, "code", "file", "0")


def test_sealed_files(tmp_path: Path) -> None:
    data, src = _fixture()
    first, second = (driver.location(tmp_path, src, i) for i in (0, 1))
    np.savez(first, **data)
    with pytest.raises(ValueError, match="inventory"):
        report._check_inventory(tmp_path, [src])
    np.savez(second, **data)
    receipts = report._check_inventory(tmp_path, [src])
    assert report._load(first, receipts[first.name]).keys() == data.keys()
    second.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        report._load(second, receipts[second.name])


# ---- Paired estimators
def test_relative_and_zero_denominator() -> None:
    frame = pd.DataFrame(dict(a_rmse=[1., 10., 0.], b_rmse=[.5, 12., 1.]))
    stats = report._pair(frame, "rmse", "a", "b", np.random.default_rng(1))
    assert (stats["wins"], stats["ties"], stats["losses"], stats["excluded"]) == (1, 0, 1, 1)
    assert stats["gain"] == pytest.approx(15.)
    assert stats["ratio_median"] == pytest.approx(.85)


@pytest.mark.parametrize("metric,gain", [("acc", 10.), ("auc", .1), ("r2", .1), ("logloss", -.1)])
def test_units(metric: str, gain: float) -> None:
    frame = pd.DataFrame({"a_"+metric: [.3, .7, np.nan], "b_"+metric: [.5, .7, .9]})
    stats = report._pair(frame, metric, "a", "b", np.random.default_rng(2))
    assert stats["gain"] == pytest.approx(gain)
    assert (stats["tables"], stats["ties"], stats["excluded"]) == (2, 1, 1)


def test_table_draws() -> None:
    meta = pd.DataFrame([dict(kind="clf", did=4, name="A", classes=2, splits=2, strict_set=1, loose_set=0)])
    scores = pd.DataFrame([dict(kind="clf", did=4, split=k, trial=j, acc=k+u, q=100+99*k)
                           for k in (0, 1) for u, j in enumerate(reg.SEEDS)])
    assert report._tables(scores, meta).acc.item() == 1.5
    with pytest.raises(ValueError):
        report._tables(scores.iloc[1:], meta)
    with pytest.raises(ValueError):
        report._tables(pd.concat([scores, scores]), meta)


def test_eligibility_is_nested() -> None:
    assert _subsets(True, 0, 0) == (False, False)
    assert _subsets(False, 1, 0) == (False, False)
    assert _subsets(False, 0, 1) == (True, False)
    assert _subsets(False, 0, 0) == (True, True)
