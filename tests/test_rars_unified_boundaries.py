"""Boundary controls for archived RARS probabilities and nested row masks."""

import copy

import numpy as np
import pandas as pd
import pytest

import audit_rars_unified_boundaries as audit


# ---- Repeated folds, signed zeros, duplicates and conservative masks
def _fixture() -> list[dict]:
    parts = [[4, 2], [3, 1], [0, 5]]
    return [dict(repeat=r, fold=f, test=p, train=[j for j in range(5, -1, -1) if j not in p])
            for r in range(10) for f, p in enumerate(parts)]


def test_reorder_and_validate() -> None:
    raw = _fixture()
    ids = audit._map_folds(raw, 4, 2)
    assert np.array_equal(ids["r0f0"][0], np.arange(4))
    assert np.array_equal(ids["r0f0"][1], [4, 5])
    assert np.array_equal(ids["r9f1"][1], [1, 2])
    wrong = copy.deepcopy(raw)
    wrong[0]["test"] = [4, 4]
    with pytest.raises(ValueError, match="complements"):
        audit._map_folds(wrong, 4, 2)
    wrong = copy.deepcopy(raw)
    wrong[2].update(train=wrong[1]["train"], test=wrong[1]["test"])
    with pytest.raises(ValueError, match="partition"):
        audit._map_folds(wrong, 4, 2)
    with pytest.raises(ValueError, match="missing"):
        audit._map_folds(raw[:-1], 4, 2)


def test_raw_and_conservative() -> None:
    x = pd.DataFrame({"a": [0., 4., np.nan], "b": [4., 3., 5.]})
    query = pd.DataFrame({"a": [-0., 3., 5., 5.], "b": [4., 4., np.nan, 7.]})
    masks = {}
    for mode in audit.MODES:
        frame = audit._frame("cls", "talent", "A", 0, x, query, {"0": 0}, mode)
        key, masks[mode] = next(audit._split_masks(frame, set(frame.rows[:3])))
        assert key == "0"
    assert masks["strict"]["own"].tolist() == [True, False, False, False]
    assert masks["loose"]["own"].tolist() == [True, True, True, False]
    keep = audit._conditions(**masks, identity=False, novel=np.array([True, True, True, False]))
    assert not (keep["new"] & keep["seen"]).any()
    assert (keep["new"] | keep["seen"]).all()
    assert keep["strict_novel"].tolist() == [False, True, True, False]
    assert not keep["loose_novel"].any()
    assert keep["loose"].sum() == 1


def test_in_scope_ids_covered_by_envelope() -> None:
    frame = audit.Frame("cls", "tabarena", "B", audit._map_folds(_fixture(), 4, 2),
                        (), [bytes([i]) for i in range(6)], 4, {})
    items = dict(audit._split_masks(frame, set(frame.rows[:4])))
    a = items["r0f0"]
    assert audit._conditions(a, a, True, None)["held_id"].all()
    b = items["r0f2"]
    assert not audit._conditions(b, b, True, None)["held_id"].any()
    b["envelope"][:] = False
    with pytest.raises(ValueError, match="escaped"):
        audit._conditions(b, b, True, None)


# ---- Replay and aggregation
@pytest.mark.parametrize("classes", [2, 4, 21])
def test_original_score_formula(classes: int) -> None:
    rng = np.random.default_rng(7)
    target = np.arange(65) % classes
    prob = rng.random((len(target), classes)).astype(np.float32)
    prob[0, 0] = 0.
    prob[1, 2:] = 0.
    scores = audit._class_values(target, prob, classes == 2)
    original = audit.bench.metrics(target, np.arange(classes), prob, np.arange(classes))
    for k, v in scores.items():
        audit._match(v, original[k])
    assert np.isnan(audit._class_values(target[:1], prob[:1], True)["auc"])
    with pytest.raises(ValueError, match="recovered"):
        audit._match(1., .99)


def test_missing_class_and_pairs() -> None:
    data = pd.DataFrame(dict(full_auc=[.5, np.nan], proposed_auc=[.6, np.nan], q=[100, 100],
                             splits=[3, 3], auc_q=[20, 0], auc_valid=[1, 0]))
    result = audit._paired(data, "auc", "full", "proposed", np.random.default_rng(0))
    assert result["tables"] == result["excluded"] == 1
    assert result["queries"] == 20 and result["original_queries"] == 200
    assert result["gain"] == pytest.approx(.1)


def test_zero_denominator() -> None:
    data = pd.DataFrame(dict(late_rmse=[0., 2., 4.], fixed_rmse=[1., 1., 6.], q=[2, 2, 2], kept=[2, 2, 2],
                             splits=[1, 1, 1], valid=[1, 1, 1]))
    result = audit._paired(data, "rmse", "late", "fixed", np.random.default_rng(0))
    assert result["tables"] == 2 and result["excluded"] == 1
    assert result["wins"] == result["losses"] == 1 and result["gain"] == 0.
    assert result["ratio_median"] == 1.
    assert result["symmetric"] == pytest.approx(100/3 - 20)
