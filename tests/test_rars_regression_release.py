"""Tests for release artifacts.

    python -m pytest tests/test_rars_regression_release.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_figures import contrasts, frontier
from _rars_reg_tables import (
    RELATED, _blend_bound, _ratios, _screen, _visible_count, access_contrasts, blend_bounds, mechanism_table,
    metric_rows, reader_contrasts, view_tradeoffs,
)
from publish_rars_regression import (
    ARTIFACTS, BUNDLE, RELEASE_MANIFEST, REPORT_FILES, RUNS, _card_json, _restore, render_card,
)


# ---- Preserve numeric edge cases without creating active markup
def test_standalone_payload_preserves_small_values():
    hostile = "</script><script>throw 1</script>"
    frame = pd.DataFrame({"x": [0., 5e-17, np.nan, np.inf, -np.inf], "name": [hostile] * 5})
    encoded = _card_json({"tables": frame})
    assert "<" not in encoded
    obj = json.loads(encoded)
    assert [t[0] for t in obj["tables"]["rows"]] == [0., 5e-17, None, "∞", "−∞"]
    assert obj["tables"]["rows"][0][1] == hostile
    page = render_card({"tables": frame})
    assert page.count('id="data"') == 1 and "<!--RARS_DATA-->" not in page and hostile not in page
    assert "https://" not in page and "fetch(" not in page


def test_ratio_boundaries():
    out = _ratios(pd.Series([0., 1., 0., 1.]), pd.Series([0., 0., 1., 4.]))
    np.testing.assert_array_equal(out, [1., np.inf, 0., .25])


def test_untouched_screen_does_not_reclassify_tuned_rows():
    names = [*sorted(RELATED), "retained", "tuned", "other"]
    rows = pd.DataFrame(dict(name=names, suite=["talent"] * (len(names)-1) + ["tabarena"],
                             exposure=["untouched"] * (len(names)-2) + ["tune", "external"]))
    assert len(RELATED) == 12
    assert rows.loc[_screen(rows), "name"].tolist() == ["retained"]


def test_write_and_fusion_contributions_add_up():
    values = dict(full=.71, subset=.56, prior=.60, reader=.62, write_only=.59, no_refit=.64,
                  late_only=.65, matched=.66, ours=.68)
    rows = pd.DataFrame([dict(suite="check", name=table, protocol="paper", method=method,
                              r2=r2, rmse=(1. - r2) ** .5, long=False)
                         for table in ("small", "large") for method, r2 in values.items()])
    result = mechanism_table(SimpleNamespace(tables=rows))
    data = result[result.scope == "all"].set_index(["start", "end"]).sort_index()
    assert data.loc[("subset", "ours"), "r2_delta"] == pytest.approx(.12)
    assert data.loc[("subset", "late_only"), "r2_delta"] == pytest.approx(.09)
    assert data.loc[("late_only", "matched"), "r2_delta"] == pytest.approx(.01)
    assert data.loc[("matched", "ours"), "r2_delta"] == pytest.approx(.02)
    assert (data.omit_one_min == data.omit_one_max).all()
    assert data.loc[("full", "ours"), "wins"] == 0


def test_reader_contrast_orientation_and_zero_tie():
    def report(errors: list[float]) -> SimpleNamespace:
        rows = [{"suite": "talent", "method": "ours", "protocol": "single", "name": name,
                 "rmse": error, "r2": 1. - error ** 2}
                for name, error in zip("abc", errors, strict=True)]
        return SimpleNamespace(tables=pd.DataFrame(rows))

    reports = dict(main=report([0., 1., 1.]), no_tree=report([0., 2., 3.]), blocks=report([0., .5, .8]))
    out = reader_contrasts(reports).set_index("vs")
    assert out.loc["no_tree", "wins"] == out.loc["blocks", "losses"] == 2
    assert (out.ties == 1).all()
    assert out.loc["no_tree", "signed_pct"] < 0 < out.loc["blocks", "signed_pct"]
    assert out.loc["blocks", "r2_delta"] < 0 < out.loc["no_tree", "r2_delta"]


# ---- Quantitative marks must be finite, in bounds and backed by measured budgets
def _budget() -> pd.DataFrame:
    rows = []
    for suite in ("tabarena", "talent"):
        for method in ("ours", "subset"):
            for label, portion in (("eighth", 8.), ("main", 15.), ("half", 33.)):
                rows.append(dict(suite=suite, method=method, scope="all", protocol="single", experiment=label,
                                 total_save_pct=100. - portion, excess_pct=(30. if method == "ours" else 90.) / portion))
    return pd.DataFrame(rows)


def _check_coordinates(text: str) -> None:
    root = ET.fromstring(text)
    width = float(root.get("width"))
    height = float(root.get("height"))
    for elem in root.iter():
        for key in ("x", "cx", "x1", "x2", "y", "cy", "y1", "y2"):
            if key in elem.attrib:
                assert 0. <= float(elem.get(key)) <= (width if "x" in key else height)


def test_budget_plot():
    rows = _budget()
    _check_coordinates(frontier(rows))
    rows.loc[0, "total_save_pct"] = 100.
    with pytest.raises(ValueError, match="positive"):
        frontier(rows)


def test_contrast_plot():
    common = dict(suite="tabarena", protocol="paper", scope="all", tables=13)
    data = pd.DataFrame([dict(**common, method=method, matrix_sum=value) for method, value in
                         dict(ours=1., subset=.98, localized=7., full=6.).items()])
    paired = pd.DataFrame([dict(**common, vs=key, wins=9, ties=1, losses=3, signed_pct=value,
                                signed_low=value - 4., signed_high=value + 4.)
                           for key, value in dict(subset=-12., full=1., localized=-24.).items()])
    svg = contrasts(data, paired)
    _check_coordinates(svg)
    assert "16.7%" in svg and "102.0%" in svg and "9 / 1 / 3" in svg

# ---- Isolate shallow access after the fixed ordered split
@pytest.mark.parametrize("pct", [25, 50, 100])
def test_visible_count_and_cross_view_provenance(pct):
    files, scores = [], []
    n, k = 323, 81
    m = (n * pct + 99) // 100
    digest = {25: "a", 50: "b", 100: "c"}[pct] * 64
    for protocol in ("single", "paper"):
        row = dict(suite="talent", name="t", protocol=protocol, split="test")
        files.append(dict(**row, part="reference", support_sha="c" * 64))
        files.append(dict(**row, part="17", support_sha="a" * 64, visible=m, visible_sha=digest))
        scores.append(dict(**row, trial="17", method="ours", n=n, k=k))
    report = SimpleNamespace(files=pd.DataFrame(files), scores=pd.DataFrame(scores))
    assert _visible_count(report, pct).tolist() == [m, m]
    report.files.loc[1, "visible_sha"] = "d" * 64
    with pytest.raises(ValueError, match="across views"):
        _visible_count(report, pct)
    report.files.loc[1, "visible"] = m - 1
    with pytest.raises(ValueError, match="budget"):
        _visible_count(report, pct)


def test_read_more_contrast_sign_and_intervals():
    data = pd.DataFrame(dict(suite="talent", protocol="single", dataset=["a", "b"]))
    for arm, err in zip(("read25", "read50", "read100", "main", "subset"), (.8, .6, .4, .4, 1.), strict=True):
        data[arm + "_rmse"], data[arm + "_r2"] = err, 1. - err ** 2
    frame = access_contrasts(data)
    assert len(frame) == 6
    pairs = frame.set_index(["start", "end"]).sort_index()
    row = pairs.loc[("read25", "read100")]
    assert row.wins == 2 and row.signed_pct == row.signed_low == row.signed_high == -50.
    assert row.r2_delta == pytest.approx(.48)
    assert pairs.at[("main", "read100"), "ties"] == 2


def test_secondary_metrics_keep_units_and_directions_separate():
    # MAE favors a different model from squared errors. Exclude all diagnostic arms.
    arms = {"full": (5., 4., .75), "ours": (4., 4., .84), "subset": (6., 3., .64),
            "localized": (6., 5., .64), "reader": (1., .9, .99)}
    rows = pd.DataFrame([dict(suite="example", protocol="single", name=name, method=method, rmse=rmse * scale,
                              mae=mae * scale, r2=r2)
                         for name, scale in [("x", 1.), ("y", 100.)] for method, (rmse, mae, r2) in arms.items()])
    data = metric_rows(rows).set_index(["metric", "method"]).sort_index()
    assert len(data) == 12
    assert data.at[("rmse", "ours"), "change_vs_full"] == -20.
    assert data.at[("r2", "ours"), "change_vs_full"] == pytest.approx(.09)
    assert data.at[("r2", "ours"), "wins_full"] == 2
    assert data.at[("mae", "ours"), "ties_full"] == 2
    assert data.at[("mae", "ours"), "avg_rank"] == 2.5
    assert data.at[("mae", "subset"), "best_or_tied"] == 2


def test_constant_blend_bound_and_score_identities():
    # Two equally weighted tasks whose error vectors point in opposite directions.
    # The single best mixture cannot cancel both errors at the same time.
    samples = []
    for name, a, b in [("x", 1., -.5), ("y", -.5, 1.)]:
        for method, t in [("subset", 0.), ("reader", 1.), ("blend25", .25), ("blend50", .5), ("blend75", .75)]:
            value = 1. - ((1 - t) * a + t * b) ** 2
            samples.append(dict(suite="talent", protocol="paper", name=name, method=method, r2=value))
        samples.append(dict(suite="talent", protocol="paper", name=name, method="ours", r2=.97))
    tables = pd.DataFrame(samples)
    bounds = blend_bounds(tables).set_index("constant_within")
    assert bounds.at["suite", "bound"] == pytest.approx(.9375)
    assert bounds.at["table", "bound"] == pytest.approx(1.)
    assert bounds.at["table", "r2_delta"] == pytest.approx(-.03)
    tables.loc[tables.method == "blend25", "r2"] += .01
    with pytest.raises(ValueError, match="Non-quadratic"):
        blend_bounds(tables)


def test_blend_bound_endpoints_and_identical_predictions():
    # No interior solution if both errors have the same direction and differ in scale.
    left = np.array([1., 0., .75, -.5])
    right = np.array([1., .75, 0., -.5])
    distance = np.array([0., .25, .25, 0.])
    np.testing.assert_allclose(_blend_bound(left, right, distance), [1., .75, .75, -.5])


def test_cross_view_tradeoffs_keep_same_table_and_separate_cost_weights():
    rows = []
    for dataset, scale in [("b", 4), ("a", 1)]:
        for protocol, views in [("single", 1), ("paper", 3)]:
            for method, factor in [("full", 1.), ("ours", .5 if dataset == "a" else .25)]:
                rows.append(dict(suite="x", name=dataset, protocol=protocol, method=method, matrix=views * factor * scale,
                                 rmse=1. if method == "full" else (1.2 if dataset == "a" else .8), r2=.8))
    tables = pd.DataFrame(rows).sample(frac=1., random_state=1)
    trade = view_tradeoffs(tables)
    pair = trade[(trade.from_protocol == "single") & (trade.from_method == "full")
                 & (trade.to_protocol == "paper") & (trade.to_method == "ours")].iloc[0]
    assert len(trade) == 6 and pair.both_lower == pair.both_higher == 1
    assert pair.median_cost_ratio == 1.125 and pair.total_cost_ratio == .9
    with pytest.raises(ValueError, match="Unpaired"):
        view_tradeoffs(tables.iloc[1:])


# ---- Portable report layout, independent of the original RARS_RESULTS
@pytest.fixture
def portable(tmp_path):
    source = tmp_path / "release"
    (source / RELEASE_MANIFEST).parent.mkdir(parents=True)
    runs = {}
    with ZipFile(source / BUNDLE, "x") as bundle:
        for key, fields in {**dict.fromkeys(RUNS, REPORT_FILES), **ARTIFACTS}.items():
            raw = json.dumps({"out": key}).encode()
            if key in RUNS:
                runs[key] = {"name": key + "_alternate", "sha256": hashlib.sha256(raw).hexdigest()}
            bundle.writestr(key + "/manifest.json", raw)
            for field in fields:
                bundle.writestr(f"{key}/{field}.csv", key + "_" + field)
    digest = hashlib.sha256((source / BUNDLE).read_bytes()).hexdigest()
    (source / RELEASE_MANIFEST).write_text(json.dumps({"runs": runs, "evidence": {BUNDLE: digest}}))
    return source


def test_portable_report_round_trip(portable, tmp_path):
    root = tmp_path / "restored"
    runs = _restore(portable, root)
    assert runs["main"] == "main_alternate"
    assert (root / runs["read50"] / "report/scores.csv").read_text() == "read50_scores"
    assert (root / runs["main"] / "native/native.csv").read_text() == "native_native"
    with pytest.raises(FileExistsError):
        _restore(portable, root)


@pytest.mark.parametrize("change", ["bundle", "list", "name", "report", "extra"])
def test_portable_rejects_wrong_release(portable, tmp_path, change):
    manifest = portable / RELEASE_MANIFEST
    meta = json.loads(manifest.read_text())
    if change == "bundle":
        meta["evidence"][BUNDLE] = "0" * 64
    elif change == "list":
        del meta["runs"]["read25"]
    elif change == "name":
        meta["runs"]["main"]["name"] = "nested/run"
    elif change == "report":
        meta["runs"]["dev"]["sha256"] = "0" * 64
    else:
        with ZipFile(portable / BUNDLE, "a") as bundle:
            bundle.writestr("other.csv", "unexpected")
        meta["evidence"][BUNDLE] = hashlib.sha256((portable / BUNDLE).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        _restore(portable, tmp_path / "rejected")
