"""Audit causal controls at native lengths without fitting anything on test data.

A800, conda tabicl. Example on development only:
    RUNNER=study_selective_native GPUS=0,1,2,3 bash scripts/study_selective.sh a206_native \
        --suites longdev --sample_seeds 17
    python scripts/study_selective_native.py --name a206_native --summary st206_native

Run the same script with --suites tabarena talent for a locked evaluation.
The default uses R from U. Use --reader fold to fit K logits on complementary
labels, --reader paired to isolate the active projection as well.
Add --memory local to exclude trees. Add --original_delta to also evaluate
the frozen a16 reader and full-table row encoding on exactly the same IDs.
Each baseline and each K mask are shared across paired interventions.
This is an accuracy and layer accounting study. Use queue_selective_transfer.py
for end-to-end latency of independent estimators.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import benchmark_selective_scale as scale
import eval_clf as bench
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import summarize_selective_scale as report
from study_selective_label_source import _verify
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Frozen modalities and data roles
CHECKOUT = Path(__file__).resolve().parents[1]
RUNS = scale.RESULTS
LOGS = report.LOGS
COLS = [
    "suite", "family", "strict_source", "row_key", "dataset", "split", "strategy", "profile",
    "policy", "trial", "n", "d", "q", "classes", "k", "tail_count", "tail_logloss", *report.QUALITY,
]
PAIR_CONTROLS = {
    "dual": ("subset", "count", "only", "baredual", "late", "shift", "shallow", "fullblend",
             "mismatchdual", "wrongdual", "suppdual", "querydual"),
    "both": ("subset", "barewrite", "columns", "support", "query", "mismatch", "wrong"),
    "shift": ("count", "columnsfix", "both"),
}
INDEX = ["suite", "dataset", "split"]
MASK = [*INDEX, "profile", "sample_seed"]


def _tasks(args: argparse.Namespace) -> list[list[dict]]:
    """Choose full tables by shape, never by performance."""
    jobs = []
    for suite in args.suites:
        single = argparse.Namespace(**vars(args))
        single.suite, single.shards, single.shard = suite, 1, 0
        for row in scale._work(single):
            n, q, d = row["support"], row["query"], row["features"]
            cost = row["splits"] * (n + q) * (n / 8192 + d / 24 + 1.)
            jobs.append((cost, row))
    if not 1 <= args.shards <= len(jobs):
        raise ValueError("Need a non-empty shard per GPU")
    tasks, loads = [[] for _ in range(args.shards)], [0.] * args.shards
    for cost, task in sorted(jobs, key=lambda t: -t[0]):
        i = int(np.argmin(loads))
        tasks[i].append(task)
        loads[i] += cost
    return tasks


def _manifest(args: argparse.Namespace, jobs: list[dict]) -> dict:
    meta = scale._fingerprint(args, jobs)
    if args.original_delta:
        meta["hashes"][str(anchor.READER)] = hashlib.sha256(anchor.READER.read_bytes()).hexdigest()
    meta["tables"] = [(r["suite"], r["dataset"]) for r in jobs]
    for name in ["native", "loo", "label_source", "anchor", "evidence", "fair"]:
        path = CHECKOUT / "scripts" / f"study_selective_{name}.py"
        meta["hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return meta


# ---- Optional controls using every full-table row embedding
ORIGINAL = ("global", "delta")


def _with_original(args: argparse.Namespace, batch: tuple) -> Iterator[tuple]:
    """Cache only the common encoder for these two controls. Each runs its own 12 deep blocks."""
    memory = None

    def methods(
        cfg: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
        ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
    ) -> Iterator[tuple]:
        nonlocal memory
        yield from study._methods(cfg, clf, x, y, seed, ids, probes, ledger, teacher, dense_cost)
        n, c = len(y), clf.n_classes_
        model = clf.model_.icl_predictor
        amp = clf.inference_config_.ICL_CONFIG.use_amp
        if memory is None:
            rows = tiled_rows(clf.model_, x[None], y[None], clf.inference_config_, cfg.encoder)
            with torch.autocast(x.device.type, enabled=amp):
                support = model.prepare_repr_cache(rows[:, :n].clone(), y[None])
            memory = (support, rows[:, :n], rows[:, n:], anchor._reader(x.device))
        support, keys, queries, reader = memory

        def baseline(delta: bool) -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                if delta:
                    pred = reader(model, support, keys, queries, ids[None])[:, :, :c]
                else:
                    pred = read_context(model, support[:, ids], queries, c)
            return pred[0].float() / clf.softmax_temperature

        for tag in ORIGINAL:
            prediction, cost = ledger.measure(lambda: baseline(tag == "delta"))
            yield tag, prediction, cost

    return fair._outputs(args, batch, args.sample_seeds, methods, study._choose, study._view)


# ---- Keep query labels strictly in scoring
def _run(args: argparse.Namespace) -> None:
    jobs = _tasks(args)[args.shard]
    root = RUNS / args.name
    root.mkdir(exist_ok=True)
    out = root / f"native_{args.shard:02d}.csv"
    with out.with_suffix(".json").open("x") as fp:
        json.dump(_manifest(args, jobs), fp, default=str, indent=2)
    anchor._path(args).touch(exist_ok=False)
    with scale._resident(True, scale.OFFICIAL), out.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=COLS)
        writer.writeheader()
        for task in jobs:
            suite, name = task["suite"], task["dataset"]
            single = argparse.Namespace(**vars(args), suite=suite)
            seen = set()
            for split, xtr, ytr, xte, yte, tr, te in scale._tables(single, task):
                if split in seen:
                    raise ValueError("Duplicate split")
                seen.add(split)
                batch = (name, split, xtr, ytr, xte)
                cases = (_with_original(args, batch) if args.original_delta
                         else study._outputs(args, batch, args.sample_seeds))
                row_key = scale._key(suite, name, split, tr, te)
                classes = np.unique(np.concatenate((ytr, yte)))
                for details, pred, labels in cases:
                    if (not np.isfinite(pred).all() or (pred < 0).any()
                            or not np.allclose(pred.sum(1), 1., atol=2.e-5)):
                        raise ValueError("Invalid probabilities")
                    record = dict(suite=suite, family=task["family"], strict_source=task["strict_source"],
                                  row_key=row_key, **details)
                    record.update(bench.metrics(yte, labels, pred, classes))
                    record.update(scale._reliability(ytr, yte, labels, pred))
                    writer.writerow({k: record[k] for k in COLS})
                    fp.flush()
            if len(seen) != task["splits"]:
                raise ValueError(f"Missing splits for {name}")


# ---- Reconcile individual per-layer traces and raw observations
def _traces(raw: pd.DataFrame, traces: list[dict]) -> pd.DataFrame:
    if len(traces) != len(raw):
        raise ValueError("Missing or extra layer traces")
    costs = []
    for observation, entry in zip(raw.itertuples(), traces):
        if any(str(getattr(observation, k)) != str(entry[k]) for k in anchor.IDENTITY):
            raise ValueError("Observation and trace identities differ")
        n, q = observation.n, observation.q
        point = observation.strategy.removeprefix("sample_")
        k = n if point == "dense" else math.ceil(n / int(observation.profile.split("/")[1]))
        slots = n if point in ("dense", "fullblend") else 0 if point == "shallow" else k
        if (slots != observation.k or entry.get("selection", n) != k or entry["probes"] != 0
                or len(entry["calls"]) != 12):
            raise ValueError("Mismatched K, probe or depth")
        stats = _verify(entry, n, q, slots)
        costs.append(dict(**stats, active_sha=entry["indices"], selected=k))
    return pd.concat((raw.reset_index(drop=True), pd.DataFrame(costs)), axis=1)


def _read(name: str) -> tuple[pd.DataFrame, dict]:
    if (LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete study")
    root = RUNS / name
    pieces, headers, expected = [], [], None
    files = sorted(root.glob("native_*.csv"))
    for i, path in enumerate(files):
        meta = json.loads(path.with_suffix(".json").read_text())
        cfg = meta["args"]
        if cfg["name"] != name or cfg["shard"] != i or cfg["shards"] != len(files):
            raise ValueError("Wrong manifest or missing shard")
        headers.append(dict(hashes=meta["hashes"], args={k: v for k, v in cfg.items() if k != "shard"}))
        if expected is None:
            expected = _tasks(argparse.Namespace(**cfg))
        keys = [[t["suite"], t["dataset"]] for t in expected[i]]
        if keys != meta["tables"]:
            raise ValueError("Unexpected table assignment")
        raw = pd.read_csv(path, dtype={"split": str})
        if set(zip(raw.suite, raw.dataset)) != set(map(tuple, keys)):
            raise ValueError("Missing or extra tables")
        for item in expected[i]:
            group = raw[(raw.suite == item["suite"]) & (raw.dataset == item["dataset"])]
            if (group.split.nunique() != item["splits"] or set(group.family) != {item["family"]}
                    or set(group.strict_source) != {item["strict_source"]}
                    or not group.n.between(item["support"], item["support_max"]).all()):
                raise ValueError("Mismatched table or split")
        with (root / f"trace_{i:02d}.jsonl").open() as fp:
            pieces.append(_traces(raw, [json.loads(line) for line in fp]))
    if not headers or any(h != headers[0] for h in headers):
        raise ValueError("Different weights or arguments between shards")
    return pd.concat(pieces, ignore_index=True), headers[0]


# ---- Matched comparisons by suite and source
def _paired(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if (df[INDEX + report.SHAPE + ["row_key"]].drop_duplicates().duplicated(INDEX).any()
            or not np.isfinite(df[report.QUALITY]).all().all()):
        raise ValueError("Non-paired queries or missing scores")
    full = df[df.strategy == "dense"].copy()
    test = df[df.strategy != "dense"].copy()
    test["sample_seed"] = test.trial
    test["point"] = test.strategy.str.removeprefix("sample_")
    extra = ORIGINAL if cfg.get("original_delta") else ()
    modes = study.MODES + extra
    expected = len(cfg["sample_seeds"]) * len(cfg["profiles"]) * len(modes)
    if (len(full) != len(df[INDEX].drop_duplicates()) or full.duplicated(INDEX).any()
            or len(test) != expected * len(full) or set(test.point) != set(modes)
            or set(test.sample_seed) != set(cfg["sample_seeds"]) or set(test.profile) != set(cfg["profiles"])
            or test.duplicated([*MASK, "point"]).any() or test.groupby(MASK).active_sha.nunique().max() != 1):
        raise ValueError("Missing arm or changed active IDs")
    scores = [*report.QUALITY, "tail_logloss"]
    pairs = []

    def compare(subject: pd.DataFrame, control: pd.DataFrame, ref: str, keys: list[str]) -> None:
        base = control.set_index(keys)[scores].add_prefix("ref_")
        part = subject.join(base, on=keys, validate="many_to_one").assign(reference=ref, precision="amp")
        if part.ref_auc.isna().any():
            raise ValueError(f"Missing reference {ref}")
        for key in scores:
            part["d_" + key] = (part[key] - part["ref_" + key]) * (100 if key in ("auc", "acc") else 1)
        pairs.append(part)

    compare(test, full, "dense", INDEX)
    for arm, refs in PAIR_CONTROLS.items():
        for ref in refs + (extra if arm == "dual" else ()):
            compare(test[test.point == arm], test[test.point == ref], ref, MASK)
    joined = pd.concat(pairs, ignore_index=True)
    return joined.assign(slots=joined.fraction, single_states=joined.state_ratio, single_pairs=joined.total_pairs)


def _export(name: str, output: str) -> None:
    data, header = _read(name)
    pairs = _paired(data, header["args"])
    table_rows, summaries = [], []
    for (profile, long), frame in pairs.groupby(["profile", pairs.n >= 16384]):
        band = "long" if long else "medium"
        table = report._tables(frame)
        summaries.append(report._summarize(table, 20000).assign(profile=profile, band=band))
        table_rows.append(table.assign(profile=profile, band=band))
    dst = RUNS / output
    dst.mkdir(exist_ok=False)
    with (dst / "config.json").open("x") as fp:
        json.dump(header, fp, indent=2)
    for label, rows in (
        ("runs", data), ("pairs", pairs), ("tables", pd.concat(table_rows)), ("summary", pd.concat(summaries)),
    ):
        rows.to_csv(dst / f"{label}.csv", index=False, mode="x")
    print(f"Verified {len(data)} traces for {len(data[INDEX].drop_duplicates())} splits at {dst}")


def main() -> None:
    """Compute every comparison without any query-specific model selection."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--suites", nargs="+", default=["longdev"], choices=("longdev", "tabarena", "talent"))
    p.add_argument("--min_train", type=int, default=8193)
    p.add_argument("--reader", choices=("loo", "fold", "paired"), default="loo")
    p.add_argument("--original_delta", action="store_true", help="Compare a16 and global encoding at the same K")
    p.add_argument("--memory", choices=("wide", "local"), default="wide")
    p.add_argument("--max_native", type=int, default=0)
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17, 71, 209])
    p.add_argument("--profiles", nargs="+", choices=("1/4", "1/2", "1/8"), default=["1/4", "1/2", "1/8"])
    p.set_defaults(
        seed=42, limit=4096, encoder="first", selectors=["sample"], catalog="a53_catalog",
        train_cap=0, query_cap=0, tabarena_repeats=1, datasets=None, ckpt=scale.OFFICIAL,
    )
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.name, args.summary or args.name])
            or any(len(set(v)) != len(v) for v in (args.suites, args.profiles, args.sample_seeds))
            or not 0 <= args.shard < args.shards or "longdev" in args.suites and len(args.suites) > 1
            or min(args.sample_seeds) < 0 or args.min_train < 8193):
        p.error("Invalid study grid")
    if args.summary:
        _export(args.name, args.summary)
    else:
        _run(args)


if __name__ == "__main__":
    main()
