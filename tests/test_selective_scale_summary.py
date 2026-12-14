"""Reject missing paired rows and dependence mistakes in the native-length experiment."""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def scale_summary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("summarize_selective_scale")


def _grid():
    args = dict(modes=["fp32"], sample_seeds=[17, 71], points=["dense/1/0", "p4_cover_top2/1/f75"],
                seed=42, timed=True, repeats=3)
    rows = []
    for dataset, delta, folds in (("a", -.01, 1), ("b", .02, 3)):
        for split in range(folds):
            for seed in args["sample_seeds"]:
                for rep in range(3):
                    for i, point in enumerate(args["points"]):
                        ms = 100 / (i + 1)
                        rows.append(dict(
                            dataset=dataset, suite="tabarena", family=dataset, strict_source=True,
                            split=str(split), row_key=dataset + str(split), precision="fp32", sample_seed=seed,
                            seed=42, n=32768, d=24, q=4096, classes=2, tail_count=0, tail_logloss=np.nan,
                            point=point, method=point.split("/")[0], views=1, actual_views=1, contexts=1 + i * 3,
                            k=i * 6144, support_slots=32768 - i * 8192, unique_support=32768 - i * 8192,
                            auc=.88 + delta * i, logloss=.4, brier=.25, ece=.02, acc=.83,
                            cold_ms=ms, fit_ms=1., predict_ms=ms - 1, repeat_ms=ms * .5,
                            peak_mib=40, cache_mib=0, repeat_diff=0, error=None, rep=rep,
                        ))
    return pd.DataFrame(rows), args


def test_table_then_suite_not_split_weighted(scale_summary):
    ss = scale_summary
    raw, args = _grid()
    data = ss._validate(raw, args)
    pairs = ss._pairs(data, ["dense/1/0"])
    table = ss._tables(pairs)
    assert len(table) == 4
    s = ss._summarize(table, 1000)
    s = s[s.point == "p4_cover_top2/1/f75"].iloc[0]
    assert s.units == 2
    assert s.d_auc == pytest.approx(.5)
    assert s.ratio_slots == pytest.approx(.75)
    assert s.ratio_support_pairs == pytest.approx(.75**2 / 4)
    assert s.speed_cold_ms == pytest.approx(2)


def test_strict_family_sensitivity_and_no_timing(scale_summary):
    ss = scale_summary
    raw, args = _grid()
    args["timed"] = False
    raw = raw[raw.rep == 0].copy()
    raw[ss.TIMES] = np.nan
    paired = ss._pairs(ss._validate(raw, args), ["dense/1/0"])
    table = ss._tables(paired)
    other = table[table.dataset == "b"].assign(suite="talent", family="fx", dataset="fx1")
    linked = table[table.dataset == "a"].assign(suite="talent", dataset="fx2", family="fx")
    extra = table.assign(suite="talent", strict_source=False)
    summary = ss._summarize(pd.concat([table, other, linked, extra]), 1000)
    s = summary[(summary.scope == "strict_source") & (summary.point == args["points"][1])].iloc[0]
    assert s.units == 3 and s.d_auc == pytest.approx(.5)
    assert "speed_cold_ms" not in summary


@pytest.mark.parametrize("defect", ["hash", "length", "partial", "seed", "invalid", "slots", "timer"])
def test_unmatched_grids_are_not_summarized(scale_summary, defect):
    raw, args = _grid()
    if defect == "partial":
        raw = raw.iloc[:-1]
    else:
        column, value = dict(hash=("row_key", "changed"), length=("q", 1024), seed=("sample_seed", 99),
                             invalid=("auc", np.nan), slots=("support_slots", 1), timer=("fit_ms", -1))[defect]
        raw.loc[0, column] = value
    with pytest.raises(ValueError):
        scale_summary._validate(raw, args)

@pytest.mark.parametrize("mode", ["conditional", "codesposterior", "codesprioridx", "codesdualmemory"])
def test_counts_calibration_work(scale_summary, mode):
    raw, args = _grid()
    method = f"a1_sample_{mode}_4096_first"
    args["points"][1] = method + "/1/f75"
    mask = raw.contexts > 1
    raw["probes"] = 0
    raw.loc[mask, ["point", "method", "contexts", "k", "probes"]] = [args["points"][1], method, 1, 24576, 2730]
    out = scale_summary._validate(raw, args)
    point = out[out.method == method].iloc[0]
    assert point.single_states == pytest.approx((24576 + 2730 + 4096) / (32768 + 4096))
    assert point.single_pairs == pytest.approx(.75 * point.single_states)
    raw.loc[mask, "probes"] = 0
    with pytest.raises(ValueError, match="probe"):
        scale_summary._validate(raw, args)

@pytest.mark.parametrize("prefix,unique", [("am", 21300), ("ash", 6144), ("acy", 24576)])
def test_multi_view_counts_all_calibration_queries(scale_summary, prefix, unique):
    raw, args = _grid()
    method = f"{prefix}_sample_repeats_4096_first"
    args["points"][1] = method + "/4/6144"
    mask = raw.contexts > 1
    raw["probes"] = 0
    cols = ["point", "method", "views", "actual_views", "probes", "unique_support"]
    raw.loc[mask, cols] = [args["points"][1], method, 4, 4, 4 * 4096, unique]
    out = scale_summary._validate(raw, args)
    point = out[out.method == method].iloc[0]
    assert point.states_per_dense_view == pytest.approx((24576 + 4 * 8192) / (32768 + 4096))
    assert point.pairs_per_dense_view == pytest.approx(point.states_per_dense_view * 6144 / 32768)
    raw.loc[mask, "probes"] = 4096
    with pytest.raises(ValueError, match="probe"):
        scale_summary._validate(raw, args)


@pytest.mark.parametrize("mode", [
    "hold", "inputraw", "repeatsraw", "direct", "codesproject", "codesprojectidx",
    "codesprojectlocal", "codesprojectfloor", "codesprojectonly", "codesprojectbase",
])
def test_no_unexecuted_probes_counted(scale_summary, mode):
    raw, args = _grid()
    method = f"a1_guided_{mode}_4096_first"
    args["points"][1] = method + "/1/f75"
    mask = raw.contexts > 1
    raw["probes"] = 0
    raw.loc[mask, ["point", "method", "contexts", "k"]] = [args["points"][1], method, 1, 24576]
    out = scale_summary._validate(raw, args)
    point = out[out.method == method].iloc[0]
    assert point.single_states == pytest.approx((24576 + 4096) / (32768 + 4096))
    raw.loc[mask, "probes"] = 2730
    with pytest.raises(ValueError, match="probe"):
        scale_summary._validate(raw, args)


def test_reject_changed_or_missing_ordered_sample(scale_summary):
    raw, args = _grid()
    mask = raw.contexts > 1
    method = "a1_sample_codesfold_4096_first"
    args["points"][1] = method + "/1/f75"
    raw["probes"] = 0
    raw["selection_sha"] = None
    raw.loc[mask, ["point", "method", "contexts", "k", "selection_sha"]] = [
        args["points"][1], method, 1, 24576, "a" * 64,
    ]
    good = scale_summary._validate(raw, args)
    assert good.loc[good.method == method, "selection_sha"].eq("a" * 64).all()
    assert good.loc[good.method != method, "selection_sha"].isna().all()
    for bad in ("0" * 64, None, "a" * 63):
        raw.loc[raw[mask].index[0], "selection_sha"] = bad
        with pytest.raises(ValueError, match="ordered K"):
            scale_summary._validate(raw, args)
