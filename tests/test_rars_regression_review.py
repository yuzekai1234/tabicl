"""Integrity tests for the independent RARS regression review.

    python -m pytest tests/test_rars_regression_review.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _rars_reg_review as review
import _rars_reg_run
from _rars_reg_data import CHECKSUM, SEEDS, seed_for
from report_rars_regression import CONTROLS, EXTRAS, STAGES, _aggregate, _export, _stage_report, _summaries


# ---- A single toy table with two protocols, three paired draws, and a tie
@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setattr(_rars_reg_run, "RESULTS", tmp_path)
    monkeypatch.setitem(review.SUITE_SIZE, "check", 1)
    files, rows = [], []
    protocols = ["single", "paper"]
    for protocol in protocols:
        for part in ("reference", *map(str, SEEDS)):
            named = dict(suite="check", name="example", split="val", protocol=protocol)
            checksum = hashlib.sha256(part.encode()).hexdigest()
            hashes = dict(data_sha="c" * 64, support_sha=checksum)
            files.append(dict(**named, **hashes, part=part, sha256=checksum, file=protocol + part))
            n, q = 40, 8
            k = n if part == "reference" else 10
            views = 1 if protocol == "single" else 8
            seed = None if part == "reference" else seed_for("example", "val", int(part))
            names = ("full", "localized") if part == "reference" else ("ours", "subset", *CONTROLS)
            for method in names:
                work = dict.fromkeys((*STAGES, *EXTRAS), 0)
                deep, pairs = k, (k + q) * k
                if method == "localized":
                    deep = 32
                    pairs = q * deep * (deep + 1)
                    work["search"] = n * q * views * 1024
                work["icl"] = 25 * pairs * views
                if method == "ours":
                    work["reader"] = 201
                    work["write"] = 33 * views
                    work["eigen"] = 72
                cost = sum(work[key] for key in STAGES)
                error = dict(full=1., subset=2., ours=1., localized=1.5).get(method, 1.3)
                rows.append(dict(**named, **hashes, method=method, trial=part, n=n, q=q, k=k, d=4, seed=seed,
                                 views=views, view_dim=4, requested=1 if views == 1 else 32, rmse=error, mae=.7,
                                 r2=1. - error ** 2, nrmse=error, matrix=cost, extended=cost + work["eigen"],
                                 stress=cost + work["eigen"], pairs=pairs, deep=deep, **work))
    scores = pd.DataFrame(rows)
    tables = _aggregate(scores)
    summary, paired = _summaries(tables)
    meta = dict(out="example", splits=1, files=len(files), protocols=protocols, check_only=False, trials=SEEDS,
                configs={"trials": {"denominator": 4}}, checkpoint=CHECKSUM, environment={}, backbone="a",
                reference="example", code={"reference": "b"})
    frames = dict(files=pd.DataFrame(files), scores=scores, tables=tables,
                  summary=summary, paired=paired, stages=_stage_report(tables))
    (tmp_path / "example").mkdir()
    _export(tmp_path / "example" / "report", frames, meta)
    return review.review("example")


# ---- Reject post-scoring edits, accidental pooling, and incomplete ledgers
def test_manifest_and_matched_reference(report):
    assert len(report.scores) == 70
    assert report.tables[report.tables.method == "ours"]["rank"].eq(1.5).all()
    review.compare_reports(report, report, matched=True)
    with (report.folder / "scores.csv").open("a") as fp:
        fp.write("\n")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        review.review("example")


def test_changed_draw_between_views(report):
    report.files.loc[1, "support_sha"] = "1" * 64
    with pytest.raises(ValueError, match="Support changes"):
        review._coverage(report)


def test_metric_identity(report):
    report.scores.loc[0, "nrmse"] += .05
    with pytest.raises(ValueError, match="normalized RMSE"):
        review._measures(report.scores)


def test_stage_coverage(report):
    report.scores.loc[0, "decoder"] += 16
    with pytest.raises(ValueError, match="matrix stages"):
        review._measures(report.scores)


def test_missing_localized_pair(report):
    report.scores.loc[report.scores.method == "localized", "pairs"] -= 32
    with pytest.raises(ValueError, match="localized positions"):
        review._measures(report.scores)


def test_changed_rank(report):
    report.tables.loc[report.tables.method == "ours", "rank"] = 1.
    with pytest.raises(ValueError, match="rank"):
        review._table_checks(report)
