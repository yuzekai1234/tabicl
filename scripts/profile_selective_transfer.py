"""Profile the frozen paired estimator and count actual shallow scoring tiles.

    RUNNER=profile_selective_transfer GPUS=2 bash scripts/study_selective.sh a243_dev --suites longdev
    python scripts/profile_selective_transfer.py --name a243_dev --summary costs_243_dev --trace a220_trace
    RUNNER=profile_selective_transfer GPUS=0,1 bash scripts/study_selective.sh a243_cost --suites tabarena talent
    python scripts/profile_selective_transfer.py --name a243_cost --summary costs_243 --trace a230_trace

The instrumented worker does not score predictions. Timers overlap. Use the
independent, uninstrumented wall grid for comparisons of end-to-end latency.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark_selective_scale as scale
import eval_clf as bench
import profile_selective as profiler
import study_selective_anchor as anchor
import study_selective_native as native
from study_selective_bound import _bounded
from study_selective_boundary import FULL, PLAIN, QUARTER
from tabicl._model._anchor_ivf import InvertedBank


# ---- A physical tile includes padding results, even when no label vote is retained.
POINTS = [FULL, PLAIN, QUARTER]
KEYS = [*native.INDEX, "row_key"]
TILES = ("centroid_scores", "list_slots", "tile_scores", "returned", "lookup_rows", "chunks")


def _counts(rows: int, groups: int, width: int, paths: int, k: int, tile: int) -> dict:
    if min(rows, groups, width, paths, k, tile) < 1 or paths > groups or k > paths * width:
        raise ValueError("Invalid retrieval dimensions")
    padded = math.ceil((rows * paths + (groups - 1) * (tile - 1)) / tile) * tile
    return dict(
        centroid_scores=rows * groups, list_slots=rows * paths * width, tile_scores=padded * width,
        returned=rows * k, lookup_rows=rows, chunks=1,
    )


@contextmanager
def _observe() -> Iterator[tuple[list, list]]:
    lookup, new = InvertedBank._lookup, profiler._new
    calls, models = [], []

    def record(bank: InvertedBank, z, paths: int, k: int, tile: int):
        groups, width = bank.keys.shape[:2]
        counts = _counts(len(z), groups, width, paths, k, tile)
        calls.append(dict(**counts, distinct=bank.size, lists=groups, paths=paths, width=width, tile=tile))
        return lookup(bank, z, paths, k, tile)

    def keep(*args):
        model = new(*args)
        models.append(model)
        return model

    with patch.object(InvertedBank, "_lookup", record), patch.object(profiler, "_new", keep):
        yield calls, models


def _measure(args: argparse.Namespace, data: tuple, point: str) -> dict:
    with _observe() as (calls, models):
        values = profiler._measure(args, data, point, 0)
    if len(models) != 1 or bool(calls) != (point == QUARTER) or values["groups"] != 1 or values["probes"]:
        raise ValueError("Unexpected fit, hidden probes or unused bank")
    n, k, q = values["n"], values["k"], values["q"]
    if k != (n if point == FULL else (n + 3) // 4):
        raise ValueError("Support count changed")
    for col in TILES:
        values[col] = sum(call[col] for call in calls)
    for col in ("distinct", "lists", "paths", "width", "tile"):
        if len({call[col] for call in calls}) > 1:
            raise ValueError("Inconsistent bank across receivers")
        values[col] = calls[0][col] if calls else 0
    values["active_sha"] = ""
    if calls:
        if values["lookup_rows"] != k + q or values["distinct"] > n:
            raise ValueError("Active and query lookups must be served once")
        values["active_sha"] = anchor._signature(models[0].ids_)
    return dict(
        **values, deep_support=12 * k, deep_queries=12 * q, deep_pairs=12 * k * (k + q),
        direct_scores=n * (k + q) if calls else 0,
        work_ratio=(values["centroid_scores"] + values["tile_scores"]) / (n * (k + q)),
        read_ratio=values["returned"] / (n * (k + q)),
    )


# ---- Independent instrumented fits on the same splits
def _run(args: argparse.Namespace) -> None:
    jobs = native._tasks(args)[args.shard]
    root = scale.RESULTS / args.name
    root.mkdir(exist_ok=True)
    path = root / f"timing_{args.shard:02d}.csv"
    meta = scale._fingerprint(args, jobs)
    for file in (__file__, profiler.__file__, native.__file__, anchor.__file__):
        p = Path(file).resolve()
        meta["hashes"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    meta["tables"] = [(job["suite"], job["dataset"]) for job in jobs]
    with path.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, indent=2, default=str)
    with path.open("x", newline="") as fp:
        writer = None
        for job in jobs:
            suite, name = job["suite"], job["dataset"]
            cfg = argparse.Namespace(**vars(args), suite=suite)
            for split, x, y, query, _, tr, te in scale._tables(cfg, job):
                key = scale._key(suite, name, split, tr, te)
                rng = random.Random(bench._seed(name, split, "transfer_cost"))
                for rep in range(-1, 3):
                    for point in rng.sample(POINTS, len(POINTS)):
                        result = _measure(args, (name, split, x, y, query, None), point)
                        row = dict(suite=suite, family=job["family"], strict_source=job["strict_source"],
                                   split=split, row_key=key, rep=rep, **result)
                        if writer is None:
                            writer = csv.DictWriter(fp, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        fp.flush()
                    print(suite, name, split, rep, flush=True)


def _audit(raw: pd.DataFrame, recorded: pd.DataFrame) -> None:
    if (raw.duplicated(KEYS + ["point", "rep"]).any() or set(raw.point) != set(POINTS)
            or set(raw.rep) != {-1, 0, 1, 2} or not raw.groupby(KEYS).size().eq(12).all()):
        raise ValueError("Missing repetitions")
    actual = raw.loc[raw.point == QUARTER].copy()
    keys = [*KEYS, "n", "q", "k", "active_sha"]
    keep = (recorded.strategy == "sample_dual") & (recorded.profile == "1/4") & (recorded.trial == 17)
    truth = recorded.loc[keep, keys]
    visit = actual[keys].drop_duplicates()
    pairs = visit.merge(truth, how="outer", indicator=True, validate="one_to_one")
    if len(pairs) != len(truth) or not pairs._merge.eq("both").all():
        raise ValueError("Different active rows from the uninstrumented trial")
    if (not actual.lookup_rows.eq(actual.k + actual.q).all()
            or not actual.tile_scores.ge(actual.list_slots).all()
            or not actual.deep_pairs.eq(12 * actual.k * (actual.k + actual.q)).all()
            or actual.groupby(KEYS)[list(TILES)].nunique().ne(1).any().any()
            or not np.isfinite(raw[["fit", "predict", "cold", "columns", "row_transformer", "icl"]]).all().all()):
        raise ValueError("Invalid arithmetic or timing")


def _report(name: str, output: str, trace: str) -> None:
    if (profiler.LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete workers")
    paths = sorted((scale.RESULTS / name).glob("timing_*.csv"))
    headers = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    spec = headers[0]["args"]
    if (len(paths) != spec["shards"] or any(
        m["hashes"] != headers[0]["hashes"] or m["args"] != dict(spec, shard=i)
        for i, m in enumerate(headers)
    )):
        raise ValueError("Inconsistent timing setup")
    raw = pd.concat([pd.read_csv(p, dtype={"split": str}) for p in paths], ignore_index=True)
    records, meta = native._read(trace)
    for path, value in meta["hashes"].items():
        if path in headers[0]["hashes"] and headers[0]["hashes"][path] != value:
            raise ValueError("Profiler uses different code")
    _audit(raw, records)
    keys = [*KEYS, "family", "strict_source", "point"]
    med = raw[raw.rep >= 0].groupby(keys, as_index=False).median(numeric_only=True)
    tables = med.groupby(["suite", "dataset", "family", "strict_source", "point"], as_index=False).mean(numeric_only=True)
    tables["band"] = np.where(tables.n >= 16384, "long", "medium")
    output_rows = []
    for (band, point), frame in tables.groupby(["band", "point"]):
        groups = list(frame.groupby("suite"))
        if len(groups) == 2:
            strict = frame[frame.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            groups.append(("strict_source", strict))
        for scope, group in groups:
            results = group.mean(numeric_only=True).to_dict()
            results.update(scope=scope, point=point, band=band, units=len(group))
            output_rows.append(results)
    dst = scale.RESULTS / output
    dst.mkdir(exist_ok=False)
    for label, frame in (("tables", tables), ("summary", pd.DataFrame(output_rows)), ("observations", raw)):
        frame.to_csv(dst / f"{label}.csv", index=False, mode="x")
    print("Verified", len(raw), "timing records")


def main() -> None:
    """Run the instrumented single-view comparison."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--suites", nargs="+", default=["longdev"], choices=("longdev", "tabarena", "talent"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--summary")
    p.add_argument("--trace")
    p.set_defaults(
        seed=42, sample_seed=17, catalog="a53_catalog", min_train=8193, max_native=0, target=8192,
        datasets=None, ckpt=scale.OFFICIAL, tabarena_repeats=1, train_cap=0, query_cap=0,
    )
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in (args.name, args.summary or args.name, args.trace or args.name))
            or not 0 <= args.shard < args.shards or bool(args.summary) != bool(args.trace)
            or set(args.suites) not in ({"longdev"}, {"tabarena", "talent"})):
        p.error("Invalid experiment")
    if args.summary:
        _report(args.name, args.summary, args.trace)
    else:
        with _bounded():
            _run(args)


if __name__ == "__main__":
    main()
