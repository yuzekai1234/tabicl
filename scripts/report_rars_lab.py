"""Summarize train-only study logs. Use python scripts/report_rars_lab.py geom1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


# ---- Equal-table, paired reporting
ROOT = Path(__file__).resolve().parents[1] / "results" / "write"


def load(folder: Path) -> pd.DataFrame:
    """Check task completeness and extract one row per intervention and dataset."""
    rows = []
    seen = set()
    for path in sorted(folder.glob("part_*.jsonl")):
        for line in path.read_text().splitlines():
            task = json.loads(line)
            if task["id"] in seen:
                raise ValueError("Duplicate task")
            seen.add(task["id"])
            if "error" in task:
                print("error", task["dataset"], task["error"][:150])
                continue
            for arm, score in task.pop("scores", {}).items():
                rows.append(dict(run=folder.name, **task, arm=arm, acc=100 * score[0], loss=score[1],
                                 auc=score[2] if len(score) >= 3 else None))
    return pd.DataFrame(rows)


def report(frame: pd.DataFrame) -> pd.DataFrame:
    """Report accuracy and negative log likelihood and stratify by number of classes and length."""
    data = frame
    def mean(mask) -> pd.Series:
        return data.loc[mask].groupby("arm")["acc"].mean()

    table = data.groupby("arm")["acc"].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "all"})
    table["arena"] = mean(data.suite != "talent")
    table["talent"] = mean(data.suite == "talent")
    table["binary"] = mean(data.c == 2)
    table["multi"] = mean((data.c > 2) & (data.c <= 10))
    table["coded"] = mean(data.c > 10)
    table["small"] = mean(data.n < 2048)
    table["long"] = mean(data.n >= 16384)
    table["nll"] = data.groupby("arm")["loss"].mean()
    if data.auc.notna().any():
        table["auc"] = data.loc[(data.suite == "tabarena") & (data.c == 2)].groupby("arm")["auc"].mean()
        table["ll"] = data.loc[(data.suite == "tabarena") & (data.c > 2)].groupby("arm")["loss"].mean()
    return table.sort_values(["n", "all"], ascending=False)


# ---- Command line
def main() -> None:
    """Print each study separately to prevent accidentally mixing non-matched runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--filter", default=".*")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        folder = ROOT / name
        data = load(folder)
        if not len(data):
            print("Empty", name)
            continue
        summary = report(data)
        print(name, len(data), len(summary))
        if args.write:
            if not (folder / "exit").exists() or (folder / "exit").read_text().strip() != "0":
                raise ValueError("Study is incomplete")
            summary.to_csv(folder / "summary.csv")
            data.to_csv(folder / "scores.csv", index=False)
        short = summary[summary.index.str.contains(args.filter)].head(args.top)
        print(short.round(4).to_string())


if __name__ == "__main__":
    main()
