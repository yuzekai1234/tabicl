"""A800 end-to-end validation across native table lengths and task suites.

Use a fresh output name, and a catalog built by catalog_selective.py.
    GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective_scale.sh scale01 \
        --suite longdev --catalog a53_catalog --train_cap 32768 --query_cap 2048 \
        --points dense/1/0 dense/4/0 p4_cover_top2/1/f75 pa_cover_soft/1/f100

A point specifies method, preprocessing views and K. For partition models
f75 means roughly .75*N support slots split among G contexts, with K
rounded up. "pa" chooses the smallest power of two giving N/G <= --target.
"p4" forces four regions. Actual slots and context counts are exported.
Use --timed for one warmup plus interleaved cold/cache observations.
Use --preloaded to retain a single on-device model across fits for ALL
methods. In those runs cold_ms means first fit+prediction after weights
are resident. Never combine the two timing policies. A bp1250 budget is
exactly one eighth of the support size, rounded up.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import time
import traceback
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import torch

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_real import FULL_READOUT, _selection_sha
from benchmark_selective_real import ANCHORS, OFFICIAL, RESULTS, SINGLE, SUBSETS, TILED, _measure, _new, _points
from tabicl import TabICLClassifier
from tabicl.selective import AnchorClassifier, AnchorEnsembleClassifier, PartitionClassifier


# ---- Matched inputs from project split metadata
BENCH = Path(bench.BENCH)
ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "fp32": (False, False, False),
    "amp": (True, False, False),
    "mixed": (True, True, False),
    "protected": (True, True, True),
}
COLUMNS = [
    "suite", "dataset", "family", "strict_source", "split", "row_key", "seed", "sample_seed", "precision", "preloaded",
    "point", "method", "rep", "n", "d", "q", "classes", "views", "k", "actual_views", "contexts",
    "support_slots", "unique_support", "probes", "selection_sha", "fit_ms", "predict_ms", "cold_ms", "repeat_ms", "peak_mib",
    "cache_mib", "repeat_diff", "auc", "logloss", "acc", "brier", "ece", "tail_count", "tail_logloss", "error",
]


def _work(args: argparse.Namespace) -> list[dict]:
    """Assign complete tables to workers by a size proxy unrelated to the scores."""
    meta = pd.read_csv(RESULTS / args.catalog / "tables.csv")
    if meta.duplicated(["suite", "dataset"]).any():
        raise ValueError("Repeated table")
    rows = meta[(meta.suite == args.suite) & meta.native_classes.astype(bool)]
    if args.suite == "longdev" and set(rows.dataset) != set(LONGDEV):
        raise ValueError("Mismatched development catalog")
    if args.suite == "talent" and set(rows.dataset).intersection(LONGDEV):
        raise ValueError("Development tables must be excluded")
    rows = rows[rows.support.between(args.min_train, args.max_native or np.inf)]
    if args.datasets:
        keep = set(args.datasets)
        rows = rows[rows.dataset.isin(keep)]
        if set(rows.dataset) != keep:
            raise ValueError("Some requested tables are unavailable")
    if not len(rows):
        raise ValueError("No eligible tables")
    n = rows.support.clip(upper=args.train_cap or np.inf)
    cost = rows.splits * (n / 8192) * (n / 8192 + rows.features / 24)
    jobs, load = [[] for _ in range(args.shards)], [0.] * args.shards
    for i, value in cost.sort_values(ascending=False, kind="stable").items():
        worker = int(np.argmin(load))
        jobs[worker].append(rows.loc[i].to_dict())
        load[worker] += value
    return jobs[args.shard]


def _tables(args: argparse.Namespace, task: dict):
    """Only load the assigned files. Match eval_clf's names, fold indices and subsampling."""
    name = task["dataset"]
    train_cap, query_cap = args.train_cap or None, args.query_cap or None
    if args.suite == "tabarena":
        stem = BENCH / "tabarena" / f"{int(task['openml'])}_{name}"
        df = pd.read_parquet(f"{stem}.parquet")
        x, y = df.drop(columns=bench.TARGET), df[bench.TARGET].astype(str).to_numpy()
        folds = json.loads(Path(f"{stem}_splits.json").read_text())["splits"]
        for split in folds:
            if split["repeat"] >= args.tabarena_repeats:
                continue
            key = f"r{split['repeat']}f{split['fold']}"
            seed = bench._seed(name, key)
            tr = bench._subsample(np.asarray(split["train"]), y, train_cap, seed)
            te = bench._subsample(np.asarray(split["test"]), y, query_cap, seed + 1)
            yield key, x.iloc[tr], y[tr], x.iloc[te], y[te], tr, te
    else:
        xtr, ytr = bench._load_talent(name, "train")
        xte, yte = bench._load_talent(name, "val" if args.suite == "longdev" else "test")
        seed = bench._seed(name, 0)
        tr = bench._subsample(np.arange(len(ytr)), ytr, train_cap, seed)
        te = bench._subsample(np.arange(len(yte)), yte, query_cap, seed + 1)
        yield "0", xtr.iloc[tr], ytr[tr], xte.iloc[te], yte[te], tr, te


def _key(suite: str, name: str, split: str, train: np.ndarray, test: np.ndarray) -> str:
    h = hashlib.sha256(f"{suite}|{name}|{split}|{len(train)}|{len(test)}".encode())
    for rows in train, test:
        h.update(np.asarray(rows, dtype="<i8").tobytes())
    return h.hexdigest()


# ---- Operating points
def _resolve(args: argparse.Namespace, point: str, n: int, mode: str) -> tuple[str, argparse.Namespace]:
    """Resolve fractions and the number of regions without using labels or predictions."""
    method, v, budget = point.split("/")
    groups = 1
    match = re.fullmatch(r"p(a|2|4|8|16|32|64|128)_(plain|cover|exchange)_(soft|hard|top2|mass90)(_cache|_pack)?", method)
    tiled = re.fullmatch(r"t(a|2|4|8|16|32|64|128)_[a-z_]+_(soft|hard|top2|mass90)_([a-z0-9]+)", method)
    if tiled:
        g = tiled[1]
        groups = int(g) if g != "a" else 2 ** max(1, math.ceil(math.log2(n / args.target)))
        method = f"t{groups}_" + method.split("_", 1)[1]
        if method not in TILED:
            raise ValueError("Unsupported tiled encoder")
    elif match:
        g = match[1]
        groups = int(g) if g != "a" else 2 ** max(1, math.ceil(math.log2(n / args.target)))
        method = f"p{groups}_" + method.split("_", 1)[1]
        if method not in SINGLE:
            raise ValueError("Unsupported number of partition contexts")
    elif method.startswith("regions"):
        groups = 4
    if budget.startswith(("f", "bp")):
        units = 10000 if budget.startswith("bp") else 100
        fraction = int(budget[2:] if units == 10000 else budget[1:])
        if not 0 < fraction <= 2 * units or (groups == 1 and method not in SUBSETS and method not in ANCHORS):
            raise ValueError("Fractional budgets require a selective method")
        k = math.ceil(n * fraction / (units * groups))
    else:
        k = int(budget)
    if k >= n:
        raise ValueError("Use an explicit dense control when K >= N")
    p = argparse.Namespace(**vars(args))
    p.amp, p.fp32_columns, p.dense_fp32_columns = MODES[mode]
    p.pool, p.pool_metric, p.sampling = True, "nca", "cycle"
    p.ckpt = args.ckpt
    p.points = [f"{method}/{v}/{k}"]
    return next(iter(_points(p).values()))


# ---- Scores and accounting
def _reliability(ytr: np.ndarray, yte: np.ndarray, classes: np.ndarray, prob: np.ndarray) -> dict:
    """Multiclass Brier score, 15-bin ECE and log loss on rare support classes."""
    all_classes, counts = np.unique(ytr, return_counts=True)
    if not np.array_equal(classes, all_classes):
        raise ValueError("Unexpected training class order")
    hits = yte[:, None] == classes[None, :]
    confidence = prob.max(1)
    correct = classes[prob.argmax(1)] == yte
    bins = np.clip((confidence * 15).astype(int), 0, 14)
    ece = np.abs(np.bincount(bins, weights=confidence - correct, minlength=15)).sum() / len(yte)
    unknown = ~hits.any(1)
    brier = (np.square(prob - hits.astype(float)).sum(1) + unknown).mean()
    tail = hits @ counts < 0.05 * len(ytr)
    losses = -np.log(np.clip((hits * prob).sum(1), 1e-15, 1))
    return dict(ece=float(ece), brier=float(brier), tail_count=int(tail.sum()),
                tail_logloss=float(losses[tail].mean()) if tail.any() else None)


def _quality(cfg: argparse.Namespace, method: str, seed: int, xtr, ytr, xte) -> tuple:
    """Untimed runs never mix pilot timing estimates with measured observations."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = _new(method, cfg, seed).fit(xtr, ytr)
        prob = clf.predict_proba(xte)
    engine = getattr(clf, "engine_", clf)
    views = sum(map(len, engine.ensemble_generator_.class_shuffles_.values()))
    stats = dict(actual_views=views, contexts=views, support_slots=views * (cfg.k or len(ytr)))
    stats.update(probes=len(getattr(clf, "probes_", ())))
    if isinstance(clf, (AnchorClassifier, AnchorEnsembleClassifier, PartitionClassifier)):
        stats.update(contexts=clf.n_contexts_, support_slots=clf.support_slots_, unique_support=clf.unique_support_)
    elif not cfg.k:
        stats.update(unique_support=len(ytr))
    if getattr(cfg, "trace_ids", False):
        stats["selection_sha"] = _selection_sha(clf)
    return stats, prob, clf.classes_


def _run(args: argparse.Namespace, task: dict, batch: tuple, writer: csv.DictWriter, fp) -> int:
    split, xtr, ytr, xte, yte, tr, te = batch
    n, q, d = len(ytr), len(yte), xtr.shape[1]
    name = task["dataset"]
    classes = np.unique(np.concatenate((ytr, yte)))
    assignment = _key(args.suite, name, split, tr, te)
    base = dict(suite=args.suite, dataset=name, split=split, n=n, q=q, d=d, classes=len(np.unique(ytr)),
                preloaded=args.preloaded,
                family=task["family"], strict_source=task["strict_source"], row_key=assignment, seed=args.seed)
    print(name, split, f"{n}+{q}x{d}", flush=True)
    errors = 0
    jobs = list(itertools.product(args.modes, args.sample_seeds, args.points))
    failed = set()
    rng = random.Random(bench._seed(name, split, "order"))
    for i in (range(-1, args.repeats) if args.timed else [0]):
        order = jobs.copy()
        rng.shuffle(order)
        for mode, trial, point in order:
            if (mode, trial, point) in failed:
                continue
            record = dict(**base, precision=mode, sample_seed=trial, point=point, rep=i)
            try:
                method, cfg = _resolve(args, point, n, mode)
                cfg.trace_ids = method.startswith("a1_sample_") or method in FULL_READOUT
                record.update(method=method, k=cfg.k, views=cfg.n_estimators)
                fn = _measure if args.timed else _quality
                stats, pred, train_classes = fn(cfg, method, bench._seed(name, split, trial), xtr, ytr, xte)
                if (not np.isfinite(pred).all() or not np.allclose(pred.sum(1), 1, atol=2e-5)
                        or np.any(pred < 0)):
                    raise ValueError("Invalid output probabilities")
                if i >= 0:
                    scores = bench.metrics(yte, train_classes, pred, classes)
                    extra = _reliability(ytr, yte, train_classes, pred)
                    writer.writerow(dict(**record, **stats, **scores, **extra))
            except Exception as exc:
                traceback.print_exc()
                writer.writerow(dict(**record, error=f"{type(exc).__name__}: {exc}"[:400]))
                failed.add((mode, trial, point))
                errors += 1
                torch.cuda.empty_cache()
            fp.flush()
        print(name, split, f"rep={i} errors={errors}", flush=True)
    return errors



# ---- Shard entry point
@contextmanager
def _resident(enabled: bool, path: Path, device: str = "cuda:0") -> Iterator[None]:
    """Share only evaluation weights in this single-worker process, never fitted table state."""
    if not enabled:
        yield
        return
    owner = TabICLClassifier(model_path=path, allow_auto_download=False, device=device)
    owner._load_model()
    owner.model_.to(device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)

    def attach(estimator: TabICLClassifier) -> None:
        if (estimator.model_path is None or Path(estimator.model_path) != path
                or estimator.device_ != torch.device(device) or owner.model_.training):
            raise ValueError("Resident benchmark must use one checkpoint and device for every fit")
        estimator.model_ = owner.model_
        estimator.model_path_ = owner.model_path_
        estimator.model_config_ = owner.model_config_.copy()

    versions = [p._version for p in owner.model_.parameters()]
    with patch.object(TabICLClassifier, "_load_model", attach):
        yield
    if versions != [p._version for p in owner.model_.parameters()]:
        raise RuntimeError("A benchmark changed resident weights")


def _fingerprint(args: argparse.Namespace, jobs: list[dict]) -> dict:
    paths = [Path(__file__), Path(bench.__file__), OFFICIAL, RESULTS / args.catalog / "tables.csv",
             ROOT / "scripts/benchmark_selective_real.py", ROOT / "scripts/eval_selective.py"]
    if args.ckpt != OFFICIAL:
        paths.append(args.ckpt)
    for subdir in ("_model", "_sklearn", "selective"):
        paths.extend(sorted((ROOT / "src/tabicl" / subdir).glob("*.py")))
    return dict(
        args=vars(args), jobs=[r["dataset"] for r in jobs], device=torch.cuda.get_device_name(),
        torch=torch.__version__, hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


def main() -> None:
    """Record every observation and return a nonzero status if any point failed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--suite", choices=("longdev", "tabarena", "talent"), default="longdev")
    p.add_argument("--catalog", default="a53_catalog")
    p.add_argument("--ckpt", type=Path, default=OFFICIAL)
    p.add_argument("--min_train", type=int, default=16384, help="Minimum raw training rows across folds")
    p.add_argument("--max_native", type=int, default=0, help="Optional upper limit on raw training rows")
    p.add_argument("--train_cap", type=int, default=0, help="Stratified cap, 0 retains all rows")
    p.add_argument("--query_cap", type=int, default=2048, help="Stratified cap, 0 retains all rows")
    p.add_argument("--tabarena_repeats", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[17])
    p.add_argument("--points", nargs="+", required=True)
    p.add_argument("--target", type=int, default=8192, help="Maximum rows per region at f100 with auto G")
    p.add_argument("--modes", nargs="+", choices=MODES, default=["fp32"])
    p.add_argument("--timed", action="store_true")
    p.add_argument("--preloaded", action="store_true", help="Reuse the same frozen weights across every timed fit")
    p.add_argument("--repeats", type=int, default=3, help="Repetitions per seed, excluding warmup, with --timed")
    args = p.parse_args()
    if (args.preloaded and (not args.timed or args.ckpt != OFFICIAL or
                           any(s.startswith("reader") for s in args.points))):
        p.error("Resident timing only supports the shared official checkpoint")
    if (not all(re.fullmatch("[A-Za-z0-9_-]+", label) for label in (args.name, args.catalog))
            or not 0 <= args.shard < args.shards or min(args.min_train, args.target, args.tabarena_repeats,
                                                       args.repeats) < 1
            or min(args.train_cap, args.query_cap, args.max_native) < 0
            or any(len(v) != len(set(v)) for v in (args.sample_seeds, args.modes, args.points))):
        p.error("Invalid shard, name, size, or duplicated operating point")
    jobs = _work(args)
    for task in jobs:
        for point in args.points:
            _resolve(args, point, min(args.train_cap or math.inf, task["support"]), args.modes[0])
    dst = RESULTS / args.name
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / f"scale_{args.shard:02d}.csv"
    start, errors, count = time.perf_counter(), 0, 0
    with path.with_suffix(".json").open("x") as fp:
        json.dump(_fingerprint(args, jobs), fp, indent=2, default=str)
    with _resident(args.preloaded, OFFICIAL), path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=COLUMNS)
        writer.writeheader()
        for task in jobs:
            seen = set()
            for batch in _tables(args, task):
                if batch[0] in seen:
                    raise ValueError("Duplicate split")
                seen.add(batch[0])
                errors += _run(args, task, batch, writer, fp)
                count += 1
            if len(seen) != task["splits"] * (args.tabarena_repeats if args.suite == "tabarena" else 1):
                raise ValueError(f"Missing splits for {task['dataset']}")
    print(f"DONE shard={args.shard} splits={count} errors={errors} elapsed={time.perf_counter() - start:.2f}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
