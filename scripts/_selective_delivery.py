"""Measured single-context estimators after the first transfer study.

Use via measure_selective_delivery.py. The same process, device, data
representation and support seed are reused across operating points; each
measurement constructs a new model. No fitted activation or dictionary can
cross into the next measurement.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import traceback
import warnings

import numpy as np
import pandas as pd
import torch

import _selective_calibrated as extra
import _selective_key_memory as key_memory
import _selective_moments as moments
import _selective_signal as signal
import _selective_uci as uci
import benchmark_selective_scale as scale
from benchmark_selective_real import _FullBlendControl, _now, _selection_sha
import eval_clf as bench
import study_selective_native as native
from study_selective_anchor import DeepLedger
from tabicl.selective import AnchorClassifier


# ---- Operating points
ORIGINAL = {
    "full": "t1_codes_first/1/0", "stock": "dense/1/0", "fullblend": "t1_codesfold_first/1/0",
    "fullunion": None,
}
# Input side channels, projection, additional conditional keys.
TERMS = {
    "late": (True, "off", False),
    "dual": (True, "dual", False),
    "only": (False, "off", False),
    "baredual": (False, "dual", False),
    "resolution": (True, "resolution", False),
    "bareresolution": (False, "resolution", False),
    "pairlate": (True, "off", True),
    "barepairlate": (False, "off", True),
    "pairdual": (True, "dual", True),
    "barepairdual": (False, "dual", True),
    "pairresolve": (True, "resolution", True),
    "barepairresolve": (False, "resolution", True),
    "momentresolve": (True, "resolution", False),
    "baremomentresolve": (False, "resolution", False),
    "unionresolve": (True, "resolution", True),
    "bareunionresolve": (False, "resolution", True),
    "unionlate": (True, "off", True),
    "bareunionlate": (False, "off", True),
}
for _method in extra.walk.VARIANTS:
    for _prefix in ("", "bare", "union", "bareunion"):
        TERMS[_prefix + _method] = (not _prefix.startswith("bare"), _method, "union" in _prefix)
ORDERED = {}
for _group in ("rank", "stats", "fast"):
    for _suffix, _policy in (("late", "off"), ("resolution", "resolution"), ("root", "root")):
        ORDERED[_group + _suffix] = (False, _policy, _group == "fast")
TERMS.update(ORDERED)
BASES = ("full", "stock")
COMMON = ["suite", "dataset", "split", "row_key"]
PLAN = COMMON + ["point", "trial"]
RECORDS = [
    *PLAN, "family", "strict_source", "n", "q", "d", "c", "rep", "position", "slots", "assigned",
    "fit_ms", "predict_ms", "cold_ms", "peak_mib", "cache_mib", "trace", "auc", "logloss", "acc",
    "ece", "brier", "tail_count", "tail_logloss", "error",
]


def _parse(name: str) -> tuple[str, int]:
    if name in ORIGINAL:
        return name, 100
    match = re.fullmatch(r"([a-z]+)([1-9][0-9]?)", name)
    if match is None or match[1] not in (*TERMS, "subset", "p"):
        raise ValueError("Unrecognized single-view operating point")
    return match[1], int(match[2])


class _FullEvidence(extra.CalibratedAnchor):
    """Use the identical quarter-budget dictionary readout with all N neural rows."""

    @torch.no_grad()
    def fit(self, X, y):
        if self.rule != "off" or self.columns or not self.keys or not self.moments:
            raise ValueError("Expected the full union readout without neural input changes")
        n, requested = len(y), self.active_rows
        try:
            self.active_rows = (n + 3) // 4
            super().fit(X, y)
        finally:
            self.active_rows = requested
        self.partition_ = self.ids_
        self.ids_ = torch.arange(n, device=self.labels_.device)
        self.support_slots_ = self.unique_support_ = n
        self.shift_ = None
        return self

    @property
    def cache_bytes_(self) -> int:
        return super().cache_bytes_ + self.partition_.untyped_storage().nbytes()

    def _forward(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _FullBlendControl._forward(self, query)


def _estimator(args: argparse.Namespace, point: str, n: int, seed: int):
    tag, percent = _parse(point)
    if tag == "fullunion":
        return _FullEvidence(scale.OFFICIAL, n, sample_seed=seed, rule="off", keys=True, moments=True)
    if tag in ORIGINAL or tag == "p":
        spec = ORIGINAL[tag] if tag in ORIGINAL else f"t1_codessample_first/1/f{percent}"
        method, cfg = scale._resolve(args, spec, n, "amp")
        return scale._new(method, cfg, seed)
    k = math.ceil(n * percent / 100)
    if tag == "subset":
        model = AnchorClassifier.from_budget(scale.OFFICIAL, k, sample_seed=seed, device="cuda:0")
        return model.set_params(row_memory="none", cross_read=False, feature_groups="none",
                                prior_shift=False, row_gain=0., blend=0.)
    if tag == "dual":
        return AnchorClassifier.from_budget(scale.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    columns, rule, keys = TERMS[tag]
    stats = tag.removeprefix("bare").startswith(("union", "moment", "stats", "fast"))
    return extra.CalibratedAnchor(
        scale.OFFICIAL, k, sample_seed=seed, columns=columns, rule=rule, keys=keys,
        moments=stats, sorted_only=tag in ORDERED,
    )


def _verify_trace(stats: dict, k: int, q: int) -> None:
    expected = dict(support=k, query=q, summary=0, calls=1, pairs=k * k, query_pairs=k * q)
    if any(stats.get(key) != [count] * 12 for key, count in expected.items()):
        raise ValueError("Missing or additional deep support or query executions")


def _measure(args: argparse.Namespace, point: str, seed: int, batch: tuple, warmup: bool) -> dict:
    _, x, y, query, target, _, _ = batch
    n, q = len(x), len(query)
    kind, budget = _parse(point)
    k = math.ceil(n * budget / 100)
    gc.collect()
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = _now()
        estimator = _estimator(args, point, n, seed)
        estimator.fit(x, y)
        b = _now()
        if warmup:
            engine = getattr(estimator, "engine_", estimator)
            ledger = DeepLedger(engine.model_.icl_predictor)
            proba, counts = ledger.measure(lambda: estimator.predict_proba(query))
            _verify_trace(counts, k, q)
        else:
            counts = None
            proba = estimator.predict_proba(query)
        c = _now()
        peak = torch.cuda.max_memory_allocated() - start
    if isinstance(estimator, AnchorClassifier):
        if (estimator.support_slots_ != k or estimator.n_contexts_ != 1 or len(estimator.probes_)
                or estimator.ids_.unique().numel() != k):
            raise ValueError("Wrong active row budget")
        if isinstance(estimator, _FullEvidence):
            assigned = hashlib.sha256(np.asarray(estimator.partition_.cpu(), dtype="<i8").tobytes()).hexdigest()
        else:
            assigned = _selection_sha(estimator)
        cache = estimator.cache_bytes_ / 2**20
    else:
        if kind != "stock":
            raise ValueError("Unexpected estimator")
        assigned, cache = "official", np.nan
    if not np.isfinite(proba).all() or np.any(proba < 0) or not np.allclose(proba.sum(1), 1., atol=2.e-5):
        raise ValueError("Invalid probabilities")
    classes = estimator.classes_
    metrics = bench.metrics(target, classes, proba, np.unique(np.concatenate([y, target])))
    metrics.update(scale._reliability(y, target, classes, proba))
    return dict(fit_ms=(b - a) * 1000, predict_ms=(c - b) * 1000, cold_ms=(c - a) * 1000,
                slots=k, assigned=assigned, peak_mib=peak / 2**20, cache_mib=cache,
                trace=json.dumps(counts, separators=(",", ":")) if counts else "", **metrics)


# ---- Frozen table definitions, no score-based subset
def _tasks(args: argparse.Namespace) -> list[dict]:
    if args.collection == "uci":
        meta = pd.read_csv(scale.RESULTS / "uci_260/summary.csv")
        if set(meta.dataset) != set(uci.TASKS) or len(meta) != len(uci.TASKS):
            raise ValueError("Incomplete UCI registration")
        rows = sorted(meta.to_dict("records"), key=lambda x: -x["n"] * (x["n"] + x["q"]))
        return [dict(r, suite="uci", family=r["dataset"], strict_source=True, splits=1) for r in rows]
    dev = args.collection == "development"
    count = 8 if dev else (32 if args.collection == "long" else 47)
    cfg = argparse.Namespace(
        suites=["longdev"] if dev else ["tabarena", "talent"], catalog="a53_catalog", shards=count,
        datasets=None, min_train=16384 if args.collection == "long" else 8193, max_native=0, train_cap=0,
    )
    plan = native._tasks(cfg)
    if len(plan) != count or not all(len(shard) == 1 for shard in plan):
        raise ValueError("Dataset inventory changed")
    return [shard[0] for shard in plan]


def _tables(args: argparse.Namespace, task: dict):
    if task["suite"] == "uci":
        name = task["dataset"]
        batch = uci.load_task(name)
        if (uci._signature(batch[-2], batch[-1]) != task["row_digest"]
                or uci.DIGESTS[uci.TASKS[name].code] != task["archive"]):
            raise ValueError("Unexpected external archive or split")
        yield batch
    else:
        yield from scale._tables(argparse.Namespace(**vars(args), suite=task["suite"]), task)


def _schedule(args: argparse.Namespace, dataset: str, split: str) -> list[tuple]:
    rng = random.Random(bench._seed(dataset, split, "delivery"))
    runs = []
    for rep in range(-1, args.repeats):
        points = args.points.copy()
        rng.shuffle(points)
        runs.extend((rep, args.seeds[0], i, p) for i, p in enumerate(points))
    others = [(s, p) for s in args.seeds[1:] for p in args.points if p not in BASES and _parse(p)[0] != "p"]
    rng.shuffle(others)
    runs.extend((0, seed, i, p) for i, (seed, p) in enumerate(others))
    return runs


def _manifest(args: argparse.Namespace, task: dict) -> dict:
    meta = native._manifest(args, [task])
    for path in [Path(__file__), Path(args.file), Path(signal.__file__), Path(key_memory.__file__),
                 Path(extra.__file__), Path(uci.__file__), Path(moments.__file__),
                 Path(extra.walk.__file__), Path(extra.ordered.__file__)]:
        meta["hashes"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return meta


def run(args: argparse.Namespace) -> int:
    """Record every failed and completed configuration for a single assigned task."""
    task = _tasks(args)[args.shard]
    root = scale.RESULTS / args.name
    root.mkdir(exist_ok=True)
    out = root / f"cold_{args.shard:02d}.csv"
    meta = _manifest(args, task)
    with out.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, default=str, indent=2)
    errors = 0
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RECORDS)
        writer.writeheader()
        for batch in _tables(args, task):
            split, X, y, query, _, tr, te = batch
            name, suite = task["dataset"], task["suite"]
            key = scale._key(suite, name, split, tr, te)
            base = dict(suite=suite, dataset=name, family=task["family"], strict_source=task["strict_source"],
                        split=split, row_key=key, n=len(X), d=X.shape[1], q=len(query), c=len(np.unique(y)))
            failed = set()
            for rep, trial, position, point in _schedule(args, name, split):
                if point in failed:
                    continue
                row = dict(**base, rep=rep, trial=trial, position=position, point=point)
                try:
                    details = _measure(args, point, bench._seed(name, split, trial), batch, rep == -1)
                    writer.writerow(dict(**row, **details))
                except Exception as exc:
                    errors += 1
                    failed.add(point)
                    traceback.print_exc()
                    writer.writerow(dict(**row, error=f"{type(exc).__name__}: {exc}"[:400]))
                    gc.collect()
                    torch.cuda.empty_cache()
                f.flush()
                print(name, split, rep, trial, point, "errors", errors, flush=True)
    return int(errors > 0)
