"""Validate and aggregate single-view experiments on the server.

    python scripts/report_selective_paper.py --arena arena --talent talent --out paper_report

Arguments are fresh/previous run names under RESULTS. Costs are per prediction
of an entire test split. Repeated seeds estimate a mean, never an ensemble.
For earlier runs use --subset-arena and --subset-talent with the matching
--subset-only outputs. The split and ordered row hashes must match.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Expected protocol
RESULTS = Path("/data/yzk/tabicl/results/selective")
METHODS = ("full", "subset", "ours", "localized")
TRIALS = {"full": [0], "subset": [17, 71, 209], "ours": [17, 71, 209], "localized": [0]}
METRICS = ("auc", "acc", "logloss", "neural", "aux", "flops")


def _controls(folder: Path, suite: str) -> dict:
    controls = {}
    for path in sorted(folder.glob("data_*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            rows = item.pop("rows", [])
            if item["suite"] != suite or len(rows) != 3 or any(r["method"] != "subset" for r in rows):
                raise ValueError(item)
            if item["row_key"] in controls:
                raise ValueError(("Duplicate control", item))
            controls[item["row_key"]] = item, rows
    return controls


def _load(folder: Path, suite: str, subset: str | None = None) -> pd.DataFrame:
    arena = suite == "tabarena"
    required = {f"r{i}f{j}" for i in range(10) for j in range(3)} if arena else {"0"}
    records = []
    controls = _controls(RESULTS / subset, suite) if subset else {}
    for path in sorted(folder.glob("data_*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item["suite"] != suite:
                continue
            rows = item.pop("rows", [])
            if subset:
                header, matched = controls.pop(item["row_key"])
                if header != item:
                    raise ValueError(("Mismatched split", item, header))
                rows.extend(matched)
            if len(rows) != 8 or len({r["assigned"] for r in rows if r["method"] == "ours"}) != 3:
                raise ValueError(item)
            paired = {m: [(r["seed"], r["assigned"], r["neural"]) for r in rows if r["method"] == m]
                      for m in ("ours", "subset")}
            if paired["ours"] != paired["subset"]:
                raise ValueError(("Mismatched selection or backbone cost", item))
            n = item["n"]
            budget = dict(full=n, subset=(n + 3) // 4, ours=(n + 3) // 4, localized=min(32, n))
            for method in METHODS:
                trials = [r for r in rows if r["method"] == method]
                if [r["seed"] for r in trials] != TRIALS[method] or any(r["k"] != budget[method] for r in trials):
                    raise ValueError((item, method))
                item[f"{method}_k"] = budget[method]
                for key in METRICS[:-1]:
                    item[f"{method}_{key}"] = np.mean([r[key] for r in trials])
                item[f"{method}_flops"] = item[f"{method}_neural"] + item[f"{method}_aux"]
            records.append(item)
    if controls:
        raise ValueError(f"Unmatched controls: {len(controls)}")
    df = pd.DataFrame(records)
    if df.row_key.duplicated().any() or not np.isfinite(df.select_dtypes("number")).all().all():
        raise ValueError("Duplicate row hash or invalid score")
    for name, group in df.groupby("dataset"):
        if set(group.split) != required or len(group) != len(required) or group.c.nunique() != 1:
            raise ValueError((name, group.split.tolist()))
    counts = df.drop_duplicates("dataset").c
    if (len(counts), sum(counts == 2), sum(counts > 10)) != ((38, 30, 0) if arena else (200, 120, 12)):
        raise ValueError(counts.value_counts())
    return df


# ---- Mean over folds first, with the same weight for each dataset
def _tables(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["suite", "dataset"])
    out = grouped.mean(numeric_only=True)
    out["splits"] = grouped.size()
    out = out.reset_index()
    out["primary"] = np.where(out.suite == "talent", "acc", np.where(out.c == 2, "auc", "logloss"))
    for m in METHODS:
        out[f"{m}_error"] = np.select(
            [out.primary == "auc", out.primary == "acc"],
            [1 - out[f"{m}_auc"], 1 - out[f"{m}_acc"]], default=out[f"{m}_logloss"]
        )
        out[f"{m}_save_pct"] = 100 * (1 - out[f"{m}_flops"] / out.full_flops)
    errors = out[[f"{m}_error" for m in METHODS]].round(14)
    best = errors.min(axis=1)
    ranks = errors.rank(axis=1, method="average")
    for m in METHODS:
        err = errors[f"{m}_error"]
        out[f"{m}_gap_pct"] = 100 * (1 - best / err.where(err > 0)).fillna(0)
        out[f"{m}_rank"] = ranks[f"{m}_error"]
    return out


def _summaries(tables: pd.DataFrame) -> pd.DataFrame:
    results = []
    for suite, t in tables.groupby("suite"):
        groups = dict(all=t, binary=t[t.c == 2], multi=t[t.c > 2], native=t[t.c <= 10], coded=t[t.c > 10],
                      long=t[t.n >= 16384], short=t[t.n < 16384], long_native=t[(t.n >= 16384) & (t.c <= 10)])
        for group, df in groups.items():
            if df.empty:
                continue
            for m in METHODS:
                diff = (df[f"{m}_error"] - df.full_error).round(14)
                cost = df[f"{m}_flops"]
                means = {k: df[f"{m}_{k}"].mean() for k in (*METRICS, "save_pct", "gap_pct", "rank")}
                results.append(dict(
                    suite=suite, group=group, tables=len(df), method=m, **means,
                    total_save_pct=100 * (1 - cost.sum() / df.full_flops.sum()),
                    cheaper=int((cost < df.full_flops).sum()),
                    wins=int((diff < 0).sum()), ties=int((diff == 0).sum()), losses=int((diff > 0).sum()),
                ))
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--arena", "--talent", "--out"):
        parser.add_argument(arg, required=True)
    parser.add_argument("--subset-arena")
    parser.add_argument("--subset-talent")
    args = parser.parse_args()
    splits = pd.concat([
        _load(RESULTS / args.arena, "tabarena", args.subset_arena),
        _load(RESULTS / args.talent, "talent", args.subset_talent),
    ])
    tables = _tables(splits)
    summary = _summaries(tables)
    dest = RESULTS / args.out
    dest.mkdir()
    for label, df in (("splits", splits), ("tables", tables), ("summary", summary)):
        df.to_csv(dest / f"selective_paper_{label}.csv", index=False, float_format="%.15g")
    fields = "suite group tables method auc acc logloss save_pct total_save_pct gap_pct rank cheaper wins ties losses"
    print(summary[fields.split()].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
