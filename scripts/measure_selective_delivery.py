"""End-to-end paired first prediction with all support work charged once.

A800 in tabicl, e.g.
    python scripts/measure_selective_delivery.py --collection development --name a263_dev --devices 3 \
        --points full stock fullblend fullunion dual25 late25 subset25 only25 baredual25 resolution25 bareresolution25 \
        pairresolve25 barepairresolve25 barepairlate25 \
        momentresolve25 baremomentresolve25 unionresolve25 bareunionresolve25 bareunionlate25 \
        barewalk25 bareroot25 barepolar25 bareunionroot25 bareunionpolar25 p25 p40 p55 p70 p85 --seeds 17 --repeats 3 --execute
    python scripts/measure_selective_delivery.py --name a263_dev --summary delivery_263_dev

One untimed ledger validation then independently rebuilt, interleaved cold
estimators with the first seed. Other seeds measure accuracy separately.
No query labels are provided to any predictor. The fresh UCI collection is
opt-in. Do not execute it before locking the set of estimators and seeds.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

import _selective_delivery as study
import queue_selective_interventions as queue
import study_selective_native as native
import summarize_selective_scale as report
from study_selective_bound import _bounded


# ---- Verify table assignments, layer costs and ordered IDs before aggregation
BASE = [*study.COMMON, "family", "strict_source", "n", "d", "q", "c"]
TIMES = ["fit_ms", "predict_ms", "cold_ms", "peak_mib", "cache_mib"]


def _validate(raw: pd.DataFrame, cfg: argparse.Namespace) -> None:
    if (not len(raw) or raw.error.notna().any() or raw.duplicated(study.PLAN + ["rep"]).any()
            or not np.isfinite(raw[["n", "q", "d", "c", "slots", *report.QUALITY, *TIMES[:-1]]]).all().all()
            or raw[["cold_ms", "peak_mib"]].le(0).any().any() or raw.assigned.isna().any()):
        raise ValueError("Inconsistent observations, incomplete run or non-finite measurements")
    for key, group in raw.groupby(native.INDEX):
        expected = set(study._schedule(cfg, key[1], key[2]))
        if (set(zip(group.rep, group.trial, group.position, group.point)) != expected
                or len(group[BASE].drop_duplicates()) != 1):
            raise ValueError("Missing assignment or changed inputs")
    active = []
    for row in raw.itertuples():
        tag, budget = study._parse(row.point)
        k = math.ceil(row.n * budget / 100)
        if row.slots != k:
            raise ValueError("Budget mismatch")
        if row.rep == -1:
            study._verify_trace(json.loads(row.trace), k, row.q)
        if tag not in (*study.BASES, "p"):
            fraction = 25 if tag in ("fullblend", "fullunion") else budget
            active.append((row.row_key, row.trial, fraction, row.assigned))
    ids = pd.DataFrame(active, columns=["key", "trial", "percent", "assigned"])
    if (len(ids) and ids.groupby(["key", "trial", "percent"]).assigned.nunique().ne(1).any()
            or raw.groupby(study.PLAN).assigned.nunique().ne(1).any()):
        raise ValueError("Active IDs differ across interventions or repeated calls")


def _load(name: str) -> tuple[pd.DataFrame, argparse.Namespace]:
    if (native.LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Not all workers succeeded")
    paths = sorted((native.RUNS / name).glob("cold_*.csv"))
    items, common, tasks = [], None, None
    for j, path in enumerate(paths):
        meta = json.loads(path.with_suffix(".json").read_text())
        args = meta["args"]
        if args.pop("shard") != j or args["name"] != name:
            raise ValueError("Unexpected worker identity")
        shared = dict(hashes=meta["hashes"], args=args)
        if common is None:
            common = shared
            cfg = argparse.Namespace(**args)
            tasks = study._tasks(cfg)
            if len(tasks) != len(paths):
                raise ValueError("Unexpected worker count")
        if common != shared:
            raise ValueError("Worker configurations differ")
        df = pd.read_csv(path, dtype={"split": str})
        info = tasks[j]
        key = info["suite"], info["dataset"]
        if (meta["tables"] != [list(key)] or set(zip(df.suite, df.dataset)) != {key}
                or df.split.nunique() != info["splits"]):
            raise ValueError("Missing table or fold")
        items.append(df)
    data = pd.concat(items, ignore_index=True)
    _validate(data, cfg)
    return data, cfg


def _collapse(raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    runs = raw[raw.rep >= 0].copy()
    costs = runs[runs.trial == seed].groupby(study.COMMON + ["point"])[TIMES].median()
    scores = runs.groupby(BASE + ["point", "trial", "slots"], as_index=False)[
        [*report.QUALITY, "tail_count", "tail_logloss"]
    ].mean()
    return scores.join(costs, on=study.COMMON + ["point"], validate="many_to_one")


def _pairs(obs: pd.DataFrame, cfg: argparse.Namespace) -> pd.DataFrame:
    frames = []
    main = obs[~obs.point.isin(study.BASES) & ~obs.point.str.fullmatch("p[0-9]+")]
    refs = [tag for tag in cfg.points if not re.fullmatch("p[0-9]+", tag)]
    for ref in refs:
        base = obs[obs.point == ref]
        ids = study.COMMON if ref in study.BASES else study.COMMON + ["trial"]
        scores = [*report.QUALITY, "tail_logloss", *TIMES]
        pair = main[main.point.ne(ref)].join(base.set_index(ids)[scores].add_prefix("ref_"),
                                              on=ids, validate="many_to_one")
        if pair.ref_auc.isna().any():
            raise ValueError("Missing accuracy or latency control")
        for key in [*report.QUALITY, "tail_logloss"]:
            pair["d_" + key] = (pair[key] - pair["ref_" + key]) * (100 if key in ("auc", "acc") else 1)
        for key in ("cold_ms", "peak_mib"):
            pair["log_speed_" + key] = np.log(pair["ref_" + key] / pair[key])
        pair["slots"] = pair.slots / pair.n
        k = pair.slots * pair.n
        pair["single_states"] = (pair.q + k) / (pair.q + pair.n)
        pair["single_pairs"] = pair.slots * pair.single_states
        frames.append(pair.assign(sample_seed=pair.trial, precision="amp", reference=ref))
    return pd.concat(frames, ignore_index=True)


# ---- Time controls are chosen without using performance
def _nearest(ms: float, reference: pd.DataFrame) -> int | None:
    gap = np.abs(np.log(reference.cold_ms / ms))
    return int(gap.idxmin()) if len(reference) and gap.min() <= np.log(1.1) + 1.e-12 else None


def _matched(obs: pd.DataFrame, first: int) -> pd.DataFrame:
    rows = []
    for _, group in obs[obs.trial.eq(first)].groupby(study.COMMON):
        pool = group[group.point.str.fullmatch("p[0-9]+") | group.point.eq("full")].sort_values("slots")
        for r in group[~group.point.str.fullmatch("p[0-9]+") & ~group.point.isin(study.ORIGINAL)].itertuples():
            idx = _nearest(r.cold_ms, pool)
            result = {key: getattr(r, key) for key in BASE + ["point", "trial", "cold_ms"]}
            result["matched"] = int(idx is not None)
            if idx is not None:
                ref = pool.loc[idx]
                result.update(control=ref.point, d_auc=100 * (r.auc - ref.auc), d_logloss=r.logloss - ref.logloss,
                              log_speed=np.log(ref.cold_ms / r.cold_ms), fraction=ref.slots / ref.n)
            rows.append(result)
    return pd.DataFrame(rows)


def _report(name: str, dest: str) -> None:
    raw, cfg = _load(name)
    obs = _collapse(raw, cfg.seeds[0])
    pairs = _pairs(obs, cfg)
    matches = _matched(obs, cfg.seeds[0])
    tables, summaries = [], []
    for long, block in pairs.groupby(pairs.n >= 16384):
        group = "long" if long else "medium"
        table = report._tables(block)
        tables.append(table.assign(band=group))
        summaries.append(report._summarize(table, 20000).assign(band=group))
    root = native.RUNS / dest
    root.mkdir(exist_ok=False)
    for tag, df in (("summary", pd.concat(summaries)), ("tables", pd.concat(tables)),
                    ("observations", obs), ("matched", matches)):
        df.to_csv(root / f"{tag}.csv", mode="x", index=False)
    print("Verified", len(raw), "measurements across", len(obs[study.COMMON].drop_duplicates()), "splits")


def main() -> None:
    """Verify, launch or summarize one named cold-start measurement."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--collection", choices=("development", "long", "followup", "uci"), default="development")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--shard", type=int)
    p.add_argument("--summary")
    p.add_argument("--points", nargs="+", default=["full", "dual25", "bareresolution25"])
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(
        seed=42, catalog="a53_catalog", target=8192, ckpt=study.scale.OFFICIAL, tabarena_repeats=1,
        train_cap=0, query_cap=0, original_delta=False, file=str(Path(__file__).resolve()),
    )
    args = p.parse_args()
    if (not all(re.fullmatch("[A-Za-z0-9_-]+", n) for n in (args.name, args.summary or args.name))
            or any(len(items) != len(set(items)) for items in (args.points, args.seeds)) or min(args.seeds) < 0
            or args.seeds[0] != 17 or args.repeats < 1 or "full" not in args.points
            or not any(study._parse(v)[0] in study.TERMS for v in args.points)):
        p.error("Invalid parameters or operation")
    if args.summary:
        _report(args.name, args.summary)
    elif args.shard is not None:
        if not 0 <= args.shard < len(study._tasks(args)):
            p.error("Invalid task assignment")
        with _bounded():
            raise SystemExit(study.run(args))
    else:
        if (not args.devices or len(set(args.devices)) != len(args.devices)
                or (native.LOGS / args.name).exists() or (native.RUNS / args.name).exists()):
            p.error("Use a fresh name and distinct devices")
        plan = []
        for i, task in enumerate(study._tasks(args)):
            cmd = [sys.executable, "-u", args.file, "--name", args.name, "--collection", args.collection,
                   "--points", *args.points, "--seeds", *map(str, args.seeds),
                   "--repeats", str(args.repeats), "--shard", str(i)]
            plan.append((i, args.name, i, cmd, task["suite"], task["dataset"]))
        args.stage = "delivery"
        print(args.collection, len(plan), "tasks", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))


if __name__ == "__main__":
    main()
