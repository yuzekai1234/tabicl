"""Audit and score the earlier TALENT catalogue, without changing the main release.

    export RARS_TALENT="$RARS_BENCH/talent/data"
    python scripts/report_rars_catalog.py --out catalog_replay --main paper_v2 --blind
    python scripts/report_rars_catalog.py --out catalog_replay --main paper_v2

Run on A800 after all workers finish. The first invocation seals an ordered,
label-blind inventory. The second repeats the checks and only then scores
the old test arrays. All overlapping scores must agree with the main report.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, TALENT, _labels, file_hash
from _rars_reg_review import _measures, _table_checks, check, review, verified
from _rars_reg_run import PROTOCOLS, experiment, read_result
from _rars_reg_tables import main_table
from compare_rars_regression import SOURCES
from replay_rars_regression import mask_outcomes
from report_rars_regression import PRIMARY, _aggregate, _export, _manifest, _records, _summaries
from run_rars_catalog import FILTERED_SHA, INDEX_SHA, INPUTS, PAPER_DATA, PARTS, inventory, jobs


# ---- Resolve overlaps by file content, not just task names or table lengths
def _input_hash(folder: Path, field: str) -> str:
    path = folder / field
    return file_hash(path) if path.is_file() else ""


def _inputs(registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sources, levels = [], []
    for row in registry.itertuples():
        root = (TALENT if row.catalog else PAPER_DATA) / row.dataset
        for field in INPUTS:
            digest = _input_hash(root, field)
            if row.paper and row.catalog:
                check(digest == _input_hash(PAPER_DATA / row.dataset, field), f"Different {row.dataset}/{field}")
            if digest:
                sources.append(dict(dataset=row.dataset, file=field, sha256=digest))
        y = _labels(root / "y_train.npy")
        check(len(y) == row.n and np.isfinite(y).all(), f"Invalid training labels {row.dataset}")
        levels.append(len(np.unique(y)))
    return registry.assign(train_levels=levels), pd.DataFrame(sources)


def _cohorts(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Make all groups from catalogue membership and training labels only."""
    extra = frame.catalog & ~frame.paper
    return dict(catalog=frame.catalog, filtered=frame.filtered, extra=extra,
                extra_multi=extra & (frame.train_levels > 2), extra_binary=extra & (frame.train_levels == 2))


def _paths(base: Path, dest: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    registry = inventory()
    parent, original = verified(base / "blind", ("files",))
    check(parent["check_only"] and parent["out"] == base.name, "Expected the primary pre-score inventory")
    first = original["files"].query("suite == 'talent'")
    check(set(first.name) == set(registry[registry.paper].dataset), "Wrong main cohort")
    with mask_outcomes(jobs(registry, True)[0]):
        registry, sources = _inputs(registry)
        counts = {name: int(mask.sum()) for name, mask in _cohorts(registry).items()}
        check(counts == dict(catalog=119, filtered=106, extra=29, extra_multi=7, extra_binary=22),
              "Unexpected group sizes")
        driver = file_hash(Path(__file__).with_name("run_rars_catalog.py"))
        parts = []
        for common, path in ((True, base), (False, dest)):
            batch = jobs(registry, common)
            meta, files = _manifest(path, path, batch, list(PROTOCOLS), SOURCES)
            keys = ("protocols", "checkpoint", "code", "backbone", "configs", "environment")
            check(all(meta[k] == parent[k] for k in keys), "Mismatched model, configuration or environment")
            records = pd.DataFrame(files)
            if common:
                match = first.merge(records, how="inner", validate="1:1")
                check(len(match) == len(records), "Shared prediction differs from primary inventory")
            else:
                for row in records.itertuples():
                    header, _ = read_result(dest.parent / row.file)
                    check(header["catalog_driver"] == driver and header["catalog_index"] == INDEX_SHA,
                          "Different catalogue driver")
            parts.append(records)
    paths = pd.concat(parts, ignore_index=True)
    check(len(paths) == 119 * 2 * len(PARTS) and paths.file.is_unique, "Incomplete archive set")
    check((paths.groupby(["name", "part"]).support_sha.nunique() == 1).all(), "Different rows between views")
    identity = dict(main=base.name, out=dest.name, source=file_hash(base / "blind/manifest.json"),
                    driver=driver, scorer=file_hash(Path(__file__)), index=INDEX_SHA, filtered=FILTERED_SHA,
                    groups=counts, config=parent["configs"], code=parent["code"], checkpoint=parent["checkpoint"],
                    trials=list(SEEDS), protocols=list(PROTOCOLS), environment=parent["environment"])
    return identity, dict(files=paths, inventory=registry, inputs=sources)


# ---- Bind the exact blind inventory before reading even a single test label
def _compare(path: Path, meta: dict, frames: dict[str, pd.DataFrame]) -> None:
    sealed, previous = verified(path, tuple(frames))
    check(sealed == dict(**meta, artifacts=sealed["artifacts"]), "Different blind run")
    for key, frame in frames.items():
        pd.testing.assert_frame_equal(previous[key], frame, check_exact=True)


def _paired_scores(shared: pd.DataFrame, archive: pd.DataFrame) -> None:
    """Do not combine the two releases if common scores, support or costs differ."""
    keys = ["suite", "name", "split", "protocol", "trial", "method"]
    metrics = ["data_sha", "support_sha", "n", "q", "d", "k", "views", "matrix", "extended", "stress",
               "mae", "rmse", "r2", "nrmse"]
    a = shared.set_index(keys)[metrics].sort_index()
    b = archive.set_index(keys)[metrics].sort_index()
    check(a.index.is_unique and b.index.is_unique, "Duplicate overlap scores")
    pd.testing.assert_frame_equal(a, b, check_exact=True, check_dtype=False)


def _summary(data: pd.DataFrame, registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cohort, mask in _cohorts(registry).items():
        chosen = registry.loc[mask, "dataset"]
        group = data.loc[data.name.isin(chosen)]
        check(group.name.nunique() == len(chosen), "Incomplete group")
        rows.append(group.assign(suite=cohort))
    summary, paired = _summaries(pd.concat(rows, ignore_index=True))
    return tuple(t[t.scope == "all"].rename(columns={"suite": "cohort"}).drop(columns="scope")
                 for t in (summary, paired))


def _score(base: Path, root: Path, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    primary = review(base.name)
    registry, paths = frames["inventory"], frames["files"]
    check(primary.manifest["artifacts"]["files.csv"] == file_hash(base / "blind/files.csv"), "Different main run")
    sources = []
    for row in registry.itertuples():
        directory = (TALENT if row.catalog else PAPER_DATA) / row.dataset
        digest = file_hash(directory / "y_test.npy")
        if row.paper and row.catalog:
            check(digest == file_hash(PAPER_DATA / row.dataset / "y_test.npy"), f"Different test data {row.dataset}")
        sources.append(dict(dataset=row.dataset, file="y_test.npy", sha256=digest))
    pieces = []
    for common, path in ((True, base), (False, root)):
        batch = jobs(registry, common)
        names = [t.name for t in batch]
        checks = paths.loc[paths.name.isin(names)].to_dict(orient="records")
        raw = pd.DataFrame(_records(path, path, batch, list(PROTOCOLS), checks))
        check(len(raw) == 70 * len(batch), "Missing scores")
        if common:
            shared = primary.scores[(primary.scores.suite == "talent") & primary.scores.name.isin(names)]
            _paired_scores(shared, raw)
        pieces.append(raw)
    scores = pd.concat(pieces, ignore_index=True)
    _measures(scores)
    old = _aggregate(scores)
    summary, paired = _summaries(old)
    _table_checks(replace(primary, scores=scores, tables=old, summary=summary, paired=paired))
    paper_only = registry.loc[~registry.catalog, "dataset"]
    other = primary.tables[(primary.tables.suite == "talent") & primary.tables.name.isin(paper_only)]
    tables = pd.concat([old, other], ignore_index=True)
    wide = main_table(replace(primary, tables=tables)).drop(columns=["screened", "exposure"])
    fields = ["dataset", "paper", "catalog", "filtered", "train_levels", "n", "q", "d"]
    wide = wide.merge(registry[fields], on=["dataset", "n", "q", "d"], validate="m:1")
    check(len(wide) == 258 and not wide.duplicated(["dataset", "protocol"]).any(), "Wrong combined coverage")
    summary, paired = _summary(old, registry)
    return dict(scores=scores, tables=old, summary=summary, paired=paired, union=wide,
                targets=pd.DataFrame(sources))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--main", default="paper_v2")
    parser.add_argument("--blind", action="store_true", help="Seal prediction manifest without scoring")
    args = parser.parse_args()
    root, base = experiment(args.out), experiment(args.main)
    blind, report = root / "blind", root / "report"
    check(root != base and not report.exists(), "Use a separate, unscored catalogue directory")
    check(blind.exists() != args.blind, "Run exactly one --blind before scoring")
    meta, frames = _paths(base, root)
    if args.blind:
        _export(blind, frames, meta)
        print("Sealed", meta["groups"], file_hash(blind / "manifest.json"))
        return
    _compare(blind, meta, frames)
    data = _score(base, root, frames)
    _export(report, data, dict(**meta, blind=file_hash(blind / "manifest.json"),
                               parent=file_hash(base / "report/manifest.json")))
    summary = data["summary"]
    print(summary.loc[(summary.protocol == "paper") & summary.method.isin(PRIMARY),
                      ["cohort", "method", "tables", "wins", "wins_subset", "median_ratio", "r2", "total_save_pct"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
