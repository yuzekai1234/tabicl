"""Check official partitions and exact feature repeats without modifying predictions.

    python scripts/audit_rars_regression.py --out paper_v2 --inputs-only
    python scripts/audit_rars_regression.py --out paper_v2 --score-unseen

The first pass does not score. The second requires the completed main report.
Both outputs live under --out. The diagnostic never changes the main result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import BENCH, TALENT, Table, Task, _arena_indices, file_hash, inputs, outcomes, score, tasks
from _rars_reg_run import SUITES, destination, experiment, read_result
from report_rars_regression import PRIMARY, _aggregate, _export, _summaries


# ---- Compare the features as delivered by the original data loader
def repeated(table: Table) -> np.ndarray:
    """Find exact training feature matches including ties, with missing values equal.

    Compress the categorical code of each successively longer row prefix.
    At every step the joint key is bounded by the square of the row count,
    so it needs no floating tolerance or probabilistic row hashing.
    """
    joined = pd.concat((table.x, table.query), ignore_index=True)
    n, total = len(table.x), len(joined)
    if total > np.sqrt(np.iinfo(np.int64).max):
        raise ValueError("Too many rows for a fixed-width key")
    code = np.zeros(total, dtype=np.int64)
    for column in joined:
        new, levels = pd.factorize(joined[column], sort=False, use_na_sentinel=False)
        code, groups = pd.factorize(code * len(levels) + new, sort=False)
        if len(groups) == total:
            return np.zeros(total - n, dtype=bool)
    return np.isin(code[n:], code[:n])


def _partitions(jobs: list[Task]) -> None:
    """Require each official row to be queried exactly once per TabArena repeat."""
    counts = {}
    for task in jobs:
        if task.suite != "tabarena":
            continue
        key = task.name, task.split.split("f")[0]
        if key not in counts:
            counts[key] = np.zeros(task.size, dtype=int)
        _, test = _arena_indices(task, task.size)
        counts[key][test] += 1
    if len(counts) != 130 or not all((v == 1).all() for v in counts.values()):
        raise ValueError("TabArena test folds do not partition a repeat")


def _source_files(jobs: list[Task]) -> pd.DataFrame:
    files = {BENCH / "splits/tabarena_reg.csv"}
    for task in jobs:
        if task.suite == "talent":
            directory = TALENT / task.name
            files.add(directory / "info.json")
            files.update(directory.glob("*.npy"))
        else:
            prefix = BENCH / "tabarena" / f"{task.did}_{task.name}"
            files.update((Path(str(prefix) + ".parquet"), Path(str(prefix) + "_splits.json")))
    rows = []
    for path in sorted(files):
        root = TALENT if path.is_relative_to(TALENT) else BENCH
        key = "talent" if root == TALENT else "benchmark"
        rows.append(dict(root=key, relative=path.relative_to(root).as_posix(),
                         size=path.stat().st_size, sha256=file_hash(path)))
    return pd.DataFrame(rows)


def inspect_inputs(folder: Path, jobs: list[Task]) -> None:
    """Record counts only. Do not change any splits or use query outcomes."""
    _partitions(jobs)
    rows = []
    for task in jobs:
        table, digest = inputs(task)
        seen = repeated(table)
        rows.append(dict(suite=task.suite, name=task.name, split=task.split, n=len(table.y), q=len(seen),
                         d=table.x.shape[1], repeated=int(seen.sum()), new=int((~seen).sum()), data_sha=digest))
    splits = pd.DataFrame(rows)
    groups = splits.groupby(["suite", "name"], sort=True)
    tables = groups[["n", "q", "d", "repeated", "new"]].mean()
    tables["min_new"] = groups.new.min()
    tables["repeat_pct"] = 100. * tables.repeated / tables.q
    export = dict(splits=splits, by_table=tables.reset_index(), sources=_source_files(jobs))
    _export(folder / "audit", export, dict(files=len(export["sources"]), splits=len(splits),
                                           tables=len(tables), auditor=file_hash(Path(__file__))))
    print(tables.groupby("suite").agg({"repeated": "sum", "new": "sum", "repeat_pct": "mean"}))
    print(tables.sort_values("repeat_pct", ascending=False).head(10))


# ---- Re-score the already frozen arrays without duplicate inputs
def unseen(folder: Path, jobs: list[Task], report: str) -> None:
    """Retain only queries whose full feature vector does not occur among training rows."""
    report_dir = folder / report
    meta = json.loads((report_dir / "manifest.json").read_text())
    if (meta["check_only"] or meta["splits"] != len(jobs) or meta["reference"] != meta["out"]
            or meta["out"] != folder.name):
        raise ValueError("Expected the complete, matched primary report")
    for name, digest in meta["artifacts"].items():
        if file_hash(report_dir / name) != digest:
            raise ValueError("Modified source report")
    old = pd.read_csv(report_dir / "scores.csv", dtype={"trial": str})
    paths = pd.read_csv(report_dir / "files.csv", dtype={"part": str})
    keys = ["suite", "name", "split"]
    raw = old[old.method.isin(PRIMARY)]
    by_split = {key: g for key, g in raw.groupby(keys)}
    hashes = {(r.suite, r.name, r.split, r.protocol, r.part): r.sha256 for r in paths.itertuples()}
    if len(hashes) != meta["files"] or len(by_split) != len(jobs):
        raise ValueError("Invalid archive coverage")
    exclude = set()
    records = []
    for task in jobs:
        table, digest = inputs(task)
        group = by_split[task.suite, task.name, task.split]
        if not (group.data_sha == digest).all():
            raise ValueError("Changed data")
        fresh = ~repeated(table)
        if not fresh.any():
            # Omit the whole table rather than evaluate an incomplete set of folds.
            exclude.add((task.suite, task.name))
            continue
        truth = outcomes(task)[fresh]
        for (protocol, part), rows in group.groupby(["protocol", "trial"]):
            path = destination(folder, task, protocol, part)
            if file_hash(path) != hashes[task.suite, task.name, task.split, protocol, part]:
                raise ValueError("Changed prediction")
            _, pred = read_result(path)
            for record in rows.to_dict(orient="records"):
                result = score(pred.means[record["method"]][fresh], truth)
                record.update(**result, q=len(truth), nrmse=result["rmse"] / truth.std() if truth.std() else np.nan)
                records.append(record)
    rows = [r for r in records if (r["suite"], r["name"]) not in exclude]
    tables = _aggregate(pd.DataFrame(rows))
    summary, paired = _summaries(tables)
    # Matrix costs describe the complete request. Never reinterpret them as
    # cost for a smaller test set in this post-hoc accuracy diagnostic.
    fields = keys[:2] + ["protocol", "method", "n", "q", "folds", "rmse", "mae", "nrmse", "r2", "vs_full",
                       "vs_subset", "rank", "improvability"]
    summary = summary[[k for k in summary if "save" not in k and "matrix" not in k and k != "added_reader_pct"]]
    frames = dict(tables=tables[fields], summary=summary, paired=paired)
    _export(folder / "unseen", frames, dict(excluded=sorted(exclude), source=file_hash(report_dir / "manifest.json"),
                                            auditor=file_hash(Path(__file__))))
    print("Excluded tables", sorted(exclude))
    print(summary.loc[summary.scope == "all", ["suite", "protocol", "method", "tables", "r2",
                                             "median_ratio", "wins_subset"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", default="report")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument("--score-unseen", action="store_true")
    args = parser.parse_args()
    dataset = [task for suite in SUITES for task in tasks(suite)]
    if args.inputs_only:
        inspect_inputs(experiment(args.out), dataset)
    else:
        unseen(experiment(args.out), dataset, experiment(args.report).name)
