"""Aggregate training-only regression sweeps on the A800.

    python scripts/report_rars_reg_rei.py --tag reg_pulse rs01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_reg_data import SEEDS
from study_rars_reg_bank import ROOT, result_path, schedule


def _records(tag: str, trials: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, details, versions = [], [], set()
    for task, trial in schedule(["internal"], trials):
        data = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
        assert data["trial"] == trial and task.name == data["dataset"] and task.suite == data["suite"]
        versions.add((data.get("mode"), data.get("protocol"), tuple(sorted(data["scores"]))))
        meta = dict(suite=task.suite, dataset=task.name, trial=trial, n=data["n"])
        details.append(dict(**meta, **data.get("diagnostics", {})))
        for label, score in data["scores"].items():
            if tag == "reg_pulse":
                mode, arm = ("off", label[6:]) if label.startswith("fixed_") else ("only", label)
            else:
                mode, arm = label.split("/")
            rows.append(dict(**meta, mode=mode, arm=arm, **score))
    if len(versions) != 1:
        raise ValueError("Mixed experiment arms")
    return pd.DataFrame(rows), pd.DataFrame(details)


def _aggregate(g: pd.DataFrame, arm: str) -> dict:
    x, y = g.rel.to_numpy(), g.dr2.to_numpy()
    d = g.better.to_numpy()
    return dict(mode=g["mode"].iat[0], arm=arm, tables=len(g), rel=x.mean(), med=np.median(x),
                logrel=100. * np.log(g.base / g.rmse).mean(), r2=g.r2.mean(), dr2=y.mean(),
                medr2=np.median(y), p10=np.quantile(x, .1), worst=x.min(), best=x.max(),
                wins=(d > 1.e-10).sum(), ties=(np.abs(d) <= 1.e-10).sum(), losses=(d < -1.e-10).sum(),
                vs_old=d.mean(), mr_old=np.median(d), improved=(x > 1.e-10).sum())


def summarize(tag: str, out: Path, trials: tuple[int, ...]) -> None:
    """Use one equal vote per table, including every failed-to-improve case."""
    raw, details = _records(tag, trials)
    raw.to_csv(out / "draws.csv", index=False)
    details.to_csv(out / "details.csv", index=False)
    item = raw.groupby(["suite", "dataset", "mode", "arm"], as_index=False).mean(numeric_only=True)
    old = "on" if tag == "reg_pulse" else "old"
    keys = ["suite", "dataset", "mode"]
    for label, key in (("off", "base"), (old, "old")):
        group = item[item.arm == label].set_index(keys)
        item = item.join(group[["rmse", "r2"]].rename(columns={"rmse": key, "r2": key + "_r2"}), on=keys)
    item["rel"] = 100. * (1. - item.rmse / item.base)
    item["dr2"] = item.r2 - item.base_r2
    item["better"] = 100. * (1. - item.rmse / item.old)
    assert np.isfinite(item[["rel", "dr2", "better"]].to_numpy()).all()
    item.to_csv(out / "tables.csv", index=False)
    rows = []
    for (_, name), group in item.groupby(["mode", "arm"]):
        for suite, panel in (("all", group), ("dev", group[group.suite == "dev"]),
                             ("tune", group[group.suite == "tune"]), ("long", group[group.n >= 16384])):
            if len(panel):
                rows.append(dict(suite=suite, **_aggregate(panel, name)))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    z = summary[(summary.suite == "all") & (summary["mode"] == "off")]
    print(tag, z.sort_values("logrel", ascending=False).head(6).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", nargs="+", required=True)
    parser.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    for name in args.tag:
        if not name.isidentifier():
            raise ValueError(name)
        dest = ROOT / name / "report"
        dest.mkdir(exist_ok=True)
        summarize(name, dest, tuple(args.trials))
