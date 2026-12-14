"""Cross-check regression study reports without reloading outcomes.

    python scripts/_rars_reg_review.py --run check_v2
    python scripts/_rars_reg_review.py --run paper_v2 eighth_v2 half_v2 uniform_v2

This is a second implementation of the core aggregation and cost checks.
Use after report_rars_regression.py, before publishing any paper tables.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _rars_reg_data import CHECK, CHECKSUM, DEV_IDS, SEEDS, TUNE, file_hash, seed_for
from _rars_reg_run import experiment
from report_rars_regression import CONTROLS, PRIMARY, STAGES


# ---- Input inventory
SPLIT = ["suite", "name", "split"]
DRAW = [*SPLIT, "protocol", "trial"]
DATASET = ["suite", "protocol", "name"]
METHODS = (*PRIMARY, *CONTROLS)
SUITE_SIZE = {"tabarena": 13, "talent": 100, "dev": len(DEV_IDS), "tune": len(TUNE), "check": len(CHECK)}
TRIALS = {"reference", *map(str, SEEDS)}
REPORT_FILES = ("files", "scores", "tables", "summary", "paired", "stages")


def check(condition: bool, description: str) -> None:
    """Make checks active under python -O too."""
    if not condition:
        raise ValueError(description)


def _close(actual: Any, expected: Any, key: str) -> None:
    if not np.allclose(actual, expected, rtol=2e-12, atol=2e-12, equal_nan=True):
        raise ValueError(f"Mismatch in {key}")


def verified(folder: Path, expected: tuple[str, ...]) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Validate every artifact in the folder manifest before parsing the numbers."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["artifacts"]
    check(set(hashes) == {name + ".csv" for name in expected}, "Incomplete manifest")
    tables = {}
    for name in expected:
        path = folder / (name + ".csv")
        check(file_hash(path) == hashes[path.name], f"Checksum mismatch for {path}")
        tables[name] = pd.read_csv(path, float_precision="round_trip", dtype={"part": str, "trial": str},
                                   keep_default_na=False, na_values=[""])
    return manifest, tables


@dataclass(frozen=True)
class Report:
    """Verified split scores, paired contrasts, and aggregate tables for one run."""

    folder: Path
    manifest: dict
    files: pd.DataFrame
    scores: pd.DataFrame
    tables: pd.DataFrame
    summary: pd.DataFrame
    paired: pd.DataFrame
    stages: pd.DataFrame

    @property
    def digest(self) -> str:
        """Bind the complete manifest, including code and CSV hashes."""
        return file_hash(self.folder / "manifest.json")

    @property
    def config(self) -> dict:
        """Return the active-row sampling and prediction configuration."""
        return self.manifest["configs"]["trials"]


# ---- Independent consistency checks at draw, table and suite level
def _coverage(report: Report) -> None:
    meta, scores = report.manifest, report.scores
    check(not meta["check_only"] and meta["out"] == report.folder.parent.name, "Expected scored run")
    check(meta["checkpoint"] == CHECKSUM and meta["trials"] == list(SEEDS), "Wrong checkpoint or draws")
    paths = report.files.rename(columns={"part": "trial"})
    check(not paths.duplicated(DRAW).any() and paths.file.is_unique, "Duplicate prediction archive")
    check(set(meta["protocols"]) <= {"single", "paper"}, "Unexpected protocol")
    check(not scores.duplicated(DRAW + ["method"]).any(), "Duplicate score")
    check(set(paths.protocol) == set(meta["protocols"]) and set(paths.trial) == TRIALS, "Wrong view or trial set")
    check(set(scores.method) == set(METHODS), "Wrong methods")
    check((paths.groupby(SPLIT).data_sha.nunique() == 1).all(), "Inputs vary within a split")
    check((paths.groupby(SPLIT + ["trial"]).support_sha.nunique() == 1).all(), "Support changes across views")
    for field in ("data_sha", "support_sha", "sha256"):
        check(paths[field].str.fullmatch("[0-9a-f]{64}").all(), f"Invalid {field}")
    suites = paths.groupby("suite").name.nunique()
    for suite, size in suites.items():
        check(size == SUITE_SIZE[suite], f"Incomplete suite {suite}")
    split_counts = paths.groupby(["suite", "name"]).split.nunique()
    expected = np.where(split_counts.index.get_level_values(0) == "tabarena", 30, 1)
    check((split_counts == expected).all() and split_counts.sum() == meta["splits"], "Missing folds")
    count = meta["splits"] * len(meta["protocols"])
    check(len(paths) == meta["files"] == count * len(TRIALS), "Unmatched archive count")
    check(len(scores) == count * (2 + (len(METHODS) - 2) * len(SEEDS)), "Unmatched score count")
    check((scores.method.isin(["full", "localized"]) == (scores.trial == "reference")).all(), "Misassigned arm")
    check((scores.trial == "reference").equals(scores.seed.isna()), "Missing draw seed")
    check((scores.groupby(DRAW).seed.nunique(dropna=False) == 1).all(), "Inconsistent seed on same trial")
    choices = scores[scores.method == "ours"]
    for r in choices.itertuples():
        check(r.seed == seed_for(r.name, r.split, int(r.trial)), "Unexpected trial seed")
    joined = scores.merge(paths[DRAW + ["data_sha", "support_sha"]], validate="m:1")
    check(len(joined) == len(scores), "Score not matched to its input and ordered support")
    shapes = scores.groupby(DRAW)[["n", "q", "d", "k", "views", "view_dim", "requested"]].nunique()
    check(shapes.eq(1).all().all(), "Mismatched view shapes")
    check((scores.groupby(SPLIT)[["n", "q", "d"]].nunique() == 1).all().all(), "Split size mismatch")
    if len(meta["protocols"]) > 1:
        # The reader sees the same data and incurs the same cost for all view counts.
        same = scores.groupby(SPLIT + ["trial", "method"])[["seed", "reader", "k"]].nunique(dropna=False)
        check(same.eq(1).all().all(), "Repeated or altered reader")
    divisor = report.config["denominator"]
    chosen = np.where(scores.trial == "reference", scores.n, (scores.n + divisor - 1) // divisor)
    check((scores.k == chosen).all(), "Incorrect rounding of the active budget")
    nominal = np.where(scores.protocol == "single", 1, np.where(scores.suite == "tabarena", 8, 32))
    check((scores.requested == nominal).all(), "Unexpected estimator request")
    check((scores.views == np.minimum(scores.requested, 2 * scores.view_dim)).all(), "Wrong view cap")


def _measures(scores: pd.DataFrame) -> None:
    check(np.isfinite(scores[["rmse", "mae", "r2", "matrix", "extended", "stress"]]).all().all(), "Nonfinite score")
    check(((scores.mae >= 0.) & (scores.rmse + 1e-12 >= scores.mae) & (scores.r2 <= 1.)).all(), "Metric bounds")
    valid = scores.nrmse.notna()
    _close(scores.nrmse[valid] ** 2, 1. - scores.r2[valid], "normalized RMSE")
    check((scores[list(STAGES)] >= 0).all().all() and (scores.matrix > 0).all(), "Invalid work")
    check(((scores.matrix <= scores.extended) & (scores.extended <= scores.stress)).all(), "Invalid cost range")
    _close(scores[list(STAGES)].sum(axis=1), scores.matrix, "matrix stages")
    _close(scores.matrix + scores.solve + scores.triangular + scores.eigen, scores.extended, "extended cost")
    proxies = ["boost_hist_proxy", "boost_read_proxy", "extra_feature_proxy", "extra_read_bound"]
    _close(scores.extended + 32 * scores[proxies].sum(axis=1), scores.stress, "proxy cost")
    ours = scores[scores.method == "ours"].set_index(DRAW).sort_index()
    direct = scores[scores.method == "subset"].set_index(DRAW).sort_index()
    backbone = ["col", "row", "icl", "decoder", "pairs", "deep"]
    check(ours[backbone].equals(direct[backbone]), "Unmatched deep operations")
    _close(ours.matrix - direct.matrix, ours.reader + ours.write, "increment over truncation")
    for method in PRIMARY:
        arm = scores[scores.method == method]
        if method == "localized":
            k = np.minimum(32, arm.n)
            _close(arm.pairs, arm.q * k * (k + 1), "localized positions")
            _close(arm.search, arm.n * arm.q * arm.views * 1024, "cosine search")
        else:
            _close(arm.pairs, arm.k * (arm.q + arm.k), "attention positions")


def _table_checks(report: Report) -> None:
    cols = DATASET + ["method"]
    metrics = ["rmse", "mae", "r2", "nrmse", "matrix", "extended", "stress", "k", "deep", "views", *STAGES]
    # The inventory guarantees equal trials per split within each arm. Flatten
    # that balanced design here, independently of the scorer's nested means.
    reduced = report.scores.groupby(cols)[metrics].mean()
    exported = report.tables.set_index(cols).sort_index()
    check(reduced.index.equals(exported.index), "Inconsistent table inventory")
    _close(reduced, exported[metrics], "equal-weight aggregation")
    main = report.tables[report.tables.method.isin(PRIMARY)]
    errors = main.pivot(index=DATASET, columns="method", values="rmse")
    for method in PRIMARY:
        low = errors.lt(errors[method], axis=0).sum(axis=1)
        tie = errors.eq(errors[method], axis=0).sum(axis=1)
        rows = main[main.method == method].set_index(DATASET).loc[errors.index]
        _close(low + (tie + 1.) / 2., rows["rank"], "rank")
        _close(100 * (errors[method] - errors.min(axis=1)) / errors[method].replace(0., 1.),
               rows.improvability, "improvability")
    all_scope = report.summary[report.summary.scope == "all"]
    for row in all_scope.itertuples():
        data = report.tables
        data = data[(data.suite == row.suite) & (data.protocol == row.protocol)]
        base = data[data.method == "full"].set_index("name")
        arm = data[data.method == row.method].set_index("name").loc[base.index]
        check(len(arm) == row.tables and arm.folds.sum() == row.splits, "Suite inventory")
        _close(100. * (1. - arm.matrix.sum() / base.matrix.sum()), row.total_save_pct, "total saving")
        _close(100. * (1. - (arm.matrix / base.matrix).mean()), row.avg_save_pct, "mean saving")
        check((arm.rmse < base.rmse).sum() == row.wins, "Full wins")
        _close(arm.r2.mean(), row.r2, "mean R2")
        _close(arm.vs_full.median(), row.median_ratio, "median relative error")
    check(len(all_scope) == len(METHODS) * report.tables.groupby(["suite", "protocol"]).ngroups, "Summary size")


def review(run: str, report: str = "report", *, root: Path | None = None) -> Report:
    """Validate a scored run in the production tree or in an isolated copy of its reports."""
    path = experiment(run)
    folder = (path if root is None else root / path.name) / experiment(report).name
    manifest, frames = verified(folder, REPORT_FILES)
    item = Report(folder, manifest, **frames)
    _coverage(item)
    _measures(item.scores)
    _table_checks(item)
    return item


def compare_reports(main: Report, auxiliary: Report, *, matched: bool = False) -> None:
    """Require the same frozen references, splits, and optionally identical drawn rows."""
    for field in ("environment", "backbone", "checkpoint", "trials", "reference"):
        check(main.manifest[field] == auxiliary.manifest[field], f"Inconsistent {field}")
    check(main.manifest["code"]["reference"] == auxiliary.manifest["code"]["reference"], "Reference code changed")
    protocols = auxiliary.manifest["protocols"]
    subset = main.files[main.files.protocol.isin(protocols)]
    check(set(subset.protocol) == set(protocols), "Missing reference views")
    cols = [*SPLIT, "protocol", "part"]
    a, b = (data.set_index(cols).sort_index() for data in (subset, auxiliary.files))
    check(a.index.equals(b.index) and a.data_sha.equals(b.data_sha), "Mismatched input tables")
    ref = a.index.get_level_values("part") == "reference"
    check(a.sha256[ref].equals(b.sha256[ref]), "Different reference predictions")
    if matched:
        check(a.support_sha.equals(b.support_sha), "Different matched supports")
        ix = [*SPLIT, "protocol", "trial"]
        fields = ["rmse", "mae", "r2", "matrix", "views"]
        direct = [r.scores[(r.scores.method == "subset") & r.scores.protocol.isin(protocols)].set_index(ix).sort_index()
                  for r in (main, auxiliary)]
        _close(direct[0][fields], direct[1][fields], "identical direct truncation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, nargs="+")
    args = parser.parse_args()
    for run in args.run:
        report = review(run)
        print(run, report.manifest["splits"], "splits,", len(report.scores), "scores,", report.digest)
