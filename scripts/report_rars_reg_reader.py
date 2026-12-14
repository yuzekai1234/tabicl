"""Score the matched reader and data-access studies against locked primary archives.

    python scripts/report_rars_reg_reader.py --out reg_blocks --matched reg_main
    python scripts/report_rars_reg_reader.py --out read25 --matched reg_main --access
    python scripts/report_rars_reg_reader.py --out reg_notree --matched reg_main --protocols single

The --matched run must already have a scored primary report. Its Full and
Localized references are reused. All supports and direct predictions are
checked before this script loads query labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, Task, digest_ids, file_hash, tasks
from _rars_reg_review import DATASET, DRAW, Report, check, compare_reports, review
from _rars_reg_run import PROTOCOLS, SUITES, destination, experiment, read_result
from report_rars_regression import (
    PRIMARY, _aggregate, _export, _manifest, _reader_costs, _records, _stage_report, _summaries,
)
from study_rars_reg_access import ACCESS, ACCESS_SOURCES, visible_rows
from study_rars_reg_reader import BLOCK_SIZE, READER_SOURCES, VARIANTS


# ---- Match the complete score-free manifests first
def _workload(
    folder: Path,
    jobs: list[Task],
    protocols: list[str],
    matched: Report,
    paths: list[dict],
    reader: str,
    access: int | None = None,
) -> pd.DataFrame:
    """Check archived controls and read the non-matrix distance costs."""
    original = matched.files[matched.files.protocol.isin(protocols)]
    fields = ["suite", "name", "split", "protocol", "part"]
    baseline = original.set_index(fields).sort_index()
    current = pd.DataFrame(paths).set_index(fields).sort_index()
    check(baseline.index.equals(current.index), "Unmatched split or trial")
    check(baseline.data_sha.equals(current.data_sha), "Training/query mismatch")
    check(baseline.support_sha.equals(current.support_sha), "Different selected rows")
    file_rows = {tuple(row[key] for key in fields): row for row in paths}
    costs = []
    for job in jobs:
        for mode in protocols:
            ref_key = (job.suite, job.name, job.split, mode, "reference")
            check(baseline.at[ref_key, "sha256"] == current.at[ref_key, "sha256"], "Reference mismatch")
            for trial in map(str, SEEDS):
                key = (job.suite, job.name, job.split, mode, trial)
                path = destination(matched.folder.parent, job, mode, trial)
                check(file_hash(path) == baseline.at[key, "sha256"], "Modified original draw")
                meta, first = read_result(path)
                _, second = read_result(destination(folder, job, mode, trial))
                check(np.array_equal(first.ids, second.ids), "Different support index")
                check(np.array_equal(first.means["subset"], second.means["subset"]), "Truncation changed")
                check(first.bills["subset"] == second.bills["subset"], "Truncation cost changed")
                if access is not None:
                    info = second.diagnostics
                    rows = visible_rows(meta["n"], first.ids, info["seed"], access)
                    digest = digest_ids(rows)
                    check(len(rows) == info["visible"] and digest == info["visible_sha"], "Wrong reader access")
                    file_rows[key].update(visible=len(rows), visible_sha=digest)
                for method in second.means:
                    work = _reader_costs(second, method)
                    if access is None:
                        check(not work["extra_nodes"] and not work["boost_hist_proxy"], "Unexpected tree work")
                    expect = reader == "blocks" and method != "subset"
                    check((work["l1"] > 0) == expect, "Rank distance cost mismatch")
                    costs.append(dict(suite=job.suite, name=job.name, split=job.split, protocol=mode,
                                      trial=trial, method=method, l1=work["l1"]))
    return pd.DataFrame(costs)


def _add_costs(raw: pd.DataFrame, work: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep the scalar L1 estimate separate from the standard matrix and solve measures."""
    costs = work.set_index(DRAW + ["method"]).l1
    matched = raw.set_index(DRAW + ["method"]).join(costs, validate="1:1").reset_index()
    check((matched.l1.isna() == (matched.trial == "reference")).all(), "Incomplete distance inventory")
    matched["l1"] = matched.l1.fillna(0).astype("int64")
    tables = _aggregate(matched)
    group = DATASET + ["method"]
    by_split = matched.groupby(group + ["split"]).l1.mean()
    average = by_split.groupby(group).mean().reset_index()
    tables = tables.merge(average, on=group, validate="1:1")
    stages = _stage_report(tables)
    keys = ["suite", "protocol", "method"]
    sums = tables[tables.method.isin(PRIMARY)].groupby(keys).l1.sum().reset_index()
    return matched, tables, stages.merge(sums, on=keys, validate="1:1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--matched", required=True)
    parser.add_argument("--access", action="store_true", help="Verify a nested reading-budget experiment")
    parser.add_argument("--report", default="report")
    parser.add_argument("--matched-report", default="report")
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=[*SUITES, "dev", "tune"])
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=PROTOCOLS)
    args = parser.parse_args()
    parent = review(args.matched, args.matched_report)
    reference = experiment(parent.manifest["reference"])
    folder = experiment(args.out)
    target = folder / experiment(args.report).name
    check(folder != parent.folder.parent and not target.exists(), "Use a fresh report directory")
    jobs = [task for suite in args.suites for task in tasks(suite)]
    sources = ACCESS_SOURCES if args.access else READER_SOURCES
    meta, paths = _manifest(folder, reference, jobs, args.protocols, sources)
    config = meta["configs"]["trials"]
    access = config.get("access")
    reader = config.get("reader", "access")
    if args.access:
        check(access in ACCESS and reader == "access", "Invalid read budget")
        check(config["catboost"] == parent.config["catboost"], "Changed tree backend")
    else:
        check(reader in VARIANTS and access is None, "Invalid reader")
        check(config["block_size"] == (BLOCK_SIZE if reader == "blocks" else None), "Unexpected block size")
    for name in ("gain", "risk_scale", "denominator", "selection"):
        check(config[name] == parent.config[name], f"Changed {name}")
    work = _workload(folder, jobs, args.protocols, parent, paths, reader, access)
    print("All arrays of ordered indices and direct predictions match", flush=True)
    scored = pd.DataFrame(_records(folder, reference, jobs, args.protocols, paths))
    scores, tables, stages = _add_costs(scored, work)
    summary, paired = _summaries(tables)
    frames = dict(files=pd.DataFrame(paths), scores=scores, tables=tables, summary=summary, paired=paired, stages=stages)
    meta.update(repeats=10, scorer=file_hash(Path(__file__)), check_only=False, matched=parent.digest)
    _export(target, frames, meta)
    compare_reports(parent, review(args.out, args.report), matched=True)
    columns = ["suite", "protocol", "median_ratio", "excess_pct", "r2", "wins", "wins_subset", "total_save_pct"]
    print(summary.loc[(summary.scope == "all") & (summary.method == "ours"), columns].to_string(index=False))


if __name__ == "__main__":
    main()
