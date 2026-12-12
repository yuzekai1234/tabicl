"""Measure the new histogram backend on real training tables in an isolated worker.

    RUNNER=study_selective_backend GPUS=0,1,2,3 bash scripts/study_selective.sh a188_backend \
        --caps 16384 0 --repeats 3 --preloaded
    python scripts/study_selective_backend.py --name a188_backend --summary c188_backend

    RUNNER=study_selective_backend GPUS=0 bash scripts/study_selective.sh a227_overlap \
        --paired --caps 8192 16384 0 --repeats 3 --preloaded
    python scripts/study_selective_backend.py --paired --name a227_overlap --summary c227_overlap

    RUNNER=study_selective_backend GPUS=0 bash scripts/study_selective.sh a236_batch \
        --paired --batched --caps 8192 16384 0 --repeats 3 --preloaded
    python scripts/study_selective_backend.py --paired --batched --name a236_batch --summary c236_batch

The paired grid only changes the execution order, streams and optional
histogram kernel. Compare the tree and probability digest in every case.
The unabridged fast and reference fits must agree on all tree parameters and
probability bytes, not only on the ROC-AUC. Save the first call separately.
Further cases intentionally have a different tree or metric fitting budget.
No external classifiers, independent suite examples or tuned thresholds.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark_selective_real as real
import benchmark_selective_scale as scale
import eval_clf as bench
from _selective_fused_histogram import histogram_backend
from _selective_splits import LONGDEV
from tabicl._model import _anchor_distinct as distinct
from tabicl._model._anchor_boost import ResidualTables

# ---- One unmodified comparator plus a small grid of fitting budgets
LOGS = Path("/data/yzk/tabicl/logs/selective")
MODEL = "a1_sample_codeslooboth_4096_first/1/f25"
GRID = {
    # method, kernel, diagonal metric updates, trees, split bins
    "full": ("t1_codes_first/1/0", False, 0, 0, 0),
    "ref": (MODEL, False, 16, 32, 128),
    "fast": (MODEL, True, 16, 32, 128),
    "few": (MODEL, True, 4, 32, 128),
    "short": (MODEL, True, 16, 16, 128),
    "half": (MODEL, True, 8, 16, 128),
    "narrow": (MODEL, True, 8, 24, 64),
    "quick": (MODEL, True, 4, 16, 64),
    "plain": (MODEL, True, 0, 16, 64),
    "early": (MODEL, True, 8, 24, 128),
}

PAIRED_MODEL = "a1_sample_codespaired_4096_first/1/f25"
PAIRED_GRID = {
    "full": GRID["full"],
    **{
        name: (PAIRED_MODEL, name.endswith("fast"), 16, 32, 128)
        for name in ("ref", "serial", "metric", "index", "fast", "serialfast", "metricfast", "indexfast")
    },
}


BATCH_GRID = {
    "full": GRID["full"],
    **{
        name: (PAIRED_MODEL, name.endswith("fast"), 16, 32, 128)
        for name in ("ref", "index", "reuse", "batch", "both", "indexfast", "reusefast", "bothfast")
    },
}


def _grid(args: argparse.Namespace) -> dict:
    if getattr(args, "batched", False):
        return BATCH_GRID
    return PAIRED_GRID if args.paired else GRID


def _digest(tree: ResidualTables) -> str:
    h = hashlib.sha256()
    for tensor in tree.tensors():
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _candidate(args: argparse.Namespace, name: str, seed: int, train, labels, query) -> tuple:
    point, fast, steps, stages, bins = _grid(args)[name]
    method, options = scale._resolve(args, point, len(labels), "amp")
    allocate, tree_fit = real._new, distinct.fit_graph
    trees = []

    def create(*values):
        clf = allocate(*values)
        if stages:
            clf.metric_steps = steps
            if args.paired:
                clf.fused_histogram = fast
        return clf

    def remember(*values, **kwargs) -> ResidualTables:
        tree = tree_fit(*values, **kwargs)
        trees.append(tree)
        return tree

    with ExitStack() as scope:
        if args.paired:
            from _selective_overlap import overlap_tree

            schedule = name.removesuffix("fast") if name not in ("ref", "fast", "full") else "reference"
            if args.batched and schedule in ("reuse", "batch", "both"):
                from _selective_batched_fit import compact_fit

                scope.enter_context(compact_fit(schedule != "batch", schedule != "reuse"))
                schedule = "index"
            scope.enter_context(overlap_tree(schedule))
        else:
            scope.enter_context(histogram_backend(fast))
        scope.enter_context(patch.object(real, "_new", create))
        scope.enter_context(patch.object(distinct, "fit_graph", remember))
        if stages:
            budget = ((4, 12, stages), 8, bins, 16384, .3)
            scope.enter_context(patch.dict(distinct.LEAF_BUDGETS, wide=budget))
        stats, pred, classes = real._measure(options, method, seed, train, labels, query)
    if (len(trees) != int(stages > 0) or not np.isfinite(pred).all() or np.any(pred < 0)
            or not np.allclose(pred.sum(1), 1., atol=2e-5)):
        raise ValueError("Missing production reader or invalid probabilities")
    stats.update(
        tree=_digest(trees[0]) if trees else "absent", prediction=hashlib.sha256(pred.tobytes()).hexdigest(),
    )
    return stats, pred, classes


# ---- Save each observation before proceeding
def _study(args: argparse.Namespace) -> None:
    args.suite, args.catalog = "longdev", "a53_catalog"
    args.ckpt, args.seed, args.target = real.OFFICIAL, 42, 8192
    args.train_cap, args.query_cap, args.min_train, args.max_native, args.datasets = 0, 0, 16384, 0, None
    dst = real.RESULTS / args.name
    dst.mkdir(exist_ok=True)
    path = dst / f"backend_{args.shard:02d}.csv"
    meta = dict(args=vars(args).copy(), grid=_grid(args))
    files = [Path(__file__), Path(__file__).with_name("_selective_fused_histogram.py"),
             Path(real.__file__), Path(scale.__file__), real.OFFICIAL]
    if args.paired:
        files.append(Path(__file__).with_name("_selective_overlap.py"))
    if args.batched:
        files.append(Path(__file__).with_name("_selective_batched_fit.py"))
    for folder in ("_model", "selective"):
        files.extend(sorted((Path(__file__).parents[1] / "src/tabicl" / folder).glob("*.py")))
    meta["sha"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with path.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, default=str, indent=2)
    writer = None
    comparisons = []
    with path.open("x", newline="") as fp, scale._resident(args.preloaded, real.OFFICIAL):
        for task in scale._work(args):
            name = task["dataset"]
            rng = random.Random(bench._seed(name, 0, "backend"))
            caps = rng.sample(args.caps, len(args.caps))
            for cap in caps:
                args.train_cap = cap
                split, x, y, query, truth, _, _ = next(scale._tables(args, task))
                seed = bench._seed(name, split, args.sample_seed)
                all_classes = np.unique(np.concatenate((y, truth)))
                for rep in range(-1, args.repeats):
                    predictions = {}
                    for key in rng.sample(list(_grid(args)), len(_grid(args))):
                        stats, pred, classes = _candidate(args, key, seed, x, y, query)
                        if args.batched:
                            predictions[key] = (pred.copy(), np.array(classes))
                        metrics = bench.metrics(truth, classes, pred, all_classes)
                        record = dict(dataset=name, cap=cap, mode=key, rep=rep, n=len(x), q=len(query), **stats, **metrics)
                        if writer is None:
                            writer = csv.DictWriter(fp, fieldnames=list(record))
                            writer.writeheader()
                        writer.writerow(record)
                        fp.flush()
                    if args.batched:
                        prior, order = predictions["ref"]
                        for key, (proba, classes) in predictions.items():
                            if not np.array_equal(classes, order) or proba.shape != prior.shape:
                                raise RuntimeError("Class alignment differs")
                            delta = np.abs(prior - proba)
                            comparisons.append(dict(
                                dataset=name, cap=cap, mode=key, rep=rep, rows=len(proba),
                                max_shift=delta.max(), mean_shift=delta.mean(),
                                decisions=int((proba.argmax(1) != prior.argmax(1)).sum()),
                            ))
                    print(name, cap, rep, flush=True)
    if args.batched:
        pd.DataFrame(comparisons).to_csv(dst / f"delta_{args.shard:02d}.csv", index=False, mode="x")


def _report(args: argparse.Namespace) -> None:
    root = real.RESULTS / args.name
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete timing run")
    parts = sorted(root.glob("backend_*.csv"))
    metas = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    spec = metas[0]["args"]
    if args.paired != spec.get("paired", False) or args.batched != spec.get("batched", False):
        raise ValueError("Must summarize the same scheduling grid")
    if len(parts) != spec["shards"] or any(
        m != dict(metas[0], args=dict(spec, shard=i)) for i, m in enumerate(metas)
    ):
        raise ValueError("Inconsistent worker metadata")
    raw = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    keys = ["dataset", "cap", "mode"]
    expected = pd.MultiIndex.from_product(
        [LONGDEV, spec["caps"], _grid(args), range(-1, spec["repeats"])], names=keys + ["rep"],
    )
    if not raw.set_index(keys + ["rep"]).sort_index().index.equals(expected.sort_values()):
        raise ValueError("Missing results")
    comparable = set(PAIRED_GRID) - {"full"} if args.paired else {"ref", "fast"}
    if args.batched:
        comparable = {"ref", "index", "reuse", "indexfast", "reusefast"}
        changes = pd.concat([pd.read_csv(root / f"delta_{i:02d}.csv") for i in range(len(parts))], ignore_index=True)
        if not changes.set_index(keys + ["rep"]).sort_index().index.equals(expected.sort_values()):
            raise RuntimeError("Missing row-wise comparisons")
        if raw[raw["mode"] != "full"].groupby(keys[:2]).tree.nunique().ne(1).any():
            raise ValueError("Tree changed during batched trial")
    same = raw[raw["mode"].isin(comparable)].groupby(keys[:2])[["tree", "prediction"]].nunique()
    repeated = raw.groupby(keys)[["tree", "prediction"]].nunique()
    if not np.isfinite(raw[["cold_ms", "auc", "logloss"]]).all().all():
        raise ValueError("Invalid metric")
    med = raw[raw.rep >= 0].groupby(keys, as_index=False).median(numeric_only=True)
    for mode in ("full", "ref"):
        ref = med[med["mode"] == mode].set_index(keys[:2])
        med = med.join(ref[["cold_ms", "auc", "logloss"]].add_prefix(mode + "_"), on=keys[:2])
        med["log_time_" + mode] = np.log(med[mode + "_cold_ms"] / med.cold_ms)
        med["auc_" + mode] = (med.auc - med[mode + "_auc"]) * 100
        med["ll_" + mode] = med.logloss - med[mode + "_logloss"]
    avg = med.groupby(["cap", "mode"], as_index=False).mean(numeric_only=True)
    for mode in ("full", "ref"):
        avg["speed_" + mode] = np.exp(avg["log_time_" + mode])
    dst = real.RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for tag, data in (("tables", med), ("summary", avg), ("pairs", raw), ("parity", same.reset_index()),
                      ("stable", repeated.reset_index())):
        data.to_csv(dst / f"{tag}.csv", mode="x", index=False)
    if args.batched:
        changes.to_csv(dst / "changes.csv", index=False, mode="x")
    print("mismatches", int(same.gt(1).any(axis=1).sum()), "unstable", int(repeated.gt(1).any(axis=1).sum()))
    print("saved", len(raw), "observations", "resident", spec["preloaded"])


def main() -> None:
    """Measure new estimator fits and compare the resulting digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--paired", action="store_true", help="Check equivalent schedules on the paired reader")
    parser.add_argument("--batched", action="store_true", help="Reuse the U axis and combine fold readout fits")
    parser.add_argument("--preloaded", action="store_true")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=17)
    parser.add_argument("--caps", type=int, nargs="+", default=[16384, 0])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (not 0 <= args.shard < args.shards <= 8 or min(args.caps) < 0 or args.repeats < 1
            or len(set(args.caps)) != len(args.caps)
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name))):
        parser.error("Invalid worker, grid or output")
    if args.batched and not args.paired:
        parser.error("--batched requires --paired")
    if args.summary:
        _report(args)
    else:
        _study(args)


if __name__ == "__main__":
    main()
