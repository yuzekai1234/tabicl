"""Frozen single-view TabArena/TALENT comparison. Run in the server checkout.

    export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
    python scripts/compare_selective_paper.py --out arena --shard 0 --shards 1 --arena-only
    python scripts/compare_selective_paper.py --out talent --shard 0 --shards 1 --talent-root /path/to/talent/data

Use a fresh output name. With multiple GPUs launch one shard per visible device.
Use --subset-only to add the matched 25% control to a previous three-method run.
Each independent split costs a full uncached prediction, including the shared
encoder for Localized PT. See _selective_neural_flops for the counting convention.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import traceback
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import _selective_flop_context as work
import _selective_sources as sources
import benchmark_selective_scale as scale
import eval_clf as bench
from _selective_screen import Screen
from study_selective_bound import _bounded
from tabicl._model._selective import cosine_neighbors, read_context


# ---- All native classification tasks in the installed suites
RESULTS = Path("/data/yzk/tabicl/results/selective")
SEEDS = (17, 71, 209)


def _tasks(talent_root: Path | None) -> list[dict]:
    if talent_root is not None:
        tasks = []
        for meta in sorted(talent_root.glob("*/info.json")):
            info = json.loads(meta.read_text())
            if info["task_type"] in ("binclass", "multiclass"):
                tasks.append(dict(suite="talent", dataset=meta.parent.name, size=int(info["train_size"])))
        if not tasks:
            raise ValueError("No TALENT tasks found")
        return sorted(tasks, key=lambda x: -x["size"])
    arena = pd.read_csv(Path(bench.BENCH) / "splits/tabarena_clf.csv")
    tasks = [dict(suite="tabarena", dataset=r["name"], openml=r.did,
                  size=int(r.NumberOfInstances)) for _, r in arena.iterrows()]
    return sorted(tasks, key=lambda x: -x["size"])


# ---- Per-query Stage 2 cosine retrieval, without Stage 2 or 3 fine-tuning
def _localized(ctx: work.Context) -> dict:
    table, n = ctx.table, ctx.k
    k = min(32, n)
    keys, query = ctx.hidden[0, :n], ctx.hidden[0, n:]
    idx = cosine_neighbors(keys, query, k)
    parts = []
    with work.ShapeTrace(table.model).capture() as trace:
        with torch.autocast("cuda", enabled=table.config.ICL_CONFIG.use_amp):
            for rows, values in zip(idx.split(512), query.split(512)):
                out = read_context(table.model.icl_predictor, ctx.active[0][rows], values[:, None], table.c)
                parts.append(out[:, 0].float() / table.clf.softmax_temperature)
    # Context.linear includes the support label projection exactly once.
    prefix = sum(ctx.linear.values())
    icl = sum(trace.actual.values())
    search = 2 * len(query) * n * keys.size(-1)
    expected = sum(2 * layer.width * len(query) * (k + 1) * k for layer in table.spec.icl)
    if trace.actual["icl_qk"] != expected or trace.actual["icl_av"] != expected:
        raise ValueError("Wrong localized attention shape")
    return dict(method="localized", k=k, seed=0, neural=prefix + icl, aux=search,
                **table.metrics(torch.cat(parts)))


def _quarter(table: work.Table, trial: int, seed: int, selection: tuple | None, subset_only: bool) -> list[dict]:
    k = (len(table.y) + 3) // 4
    ids, select = selection if selection is not None else work._select(table, k, seed, False)
    ctx = work.Context(table, ids)
    raw = ctx.evaluate()
    subset = dict(method="subset", k=k, seed=trial, neural=sum(raw.cost.values()),
                  aux=select["total"].get("matmul", 0), assigned=raw.key, **table.metrics(raw.logits))
    if subset_only:
        return [subset]
    shift, prior = work._prevalence(table, ids)
    src, scores, reader = sources.prepare(table, ids, seed, "sparse")
    delta, write = work._write(ctx, scores, src.order, "resolution")
    result = ctx.evaluate(delta)
    logits, end = work._final(result.logits, shift, scores[k:])
    aux = sum(b["total"].get("matmul", 0) for b in (select, prior, reader, write, end))
    ours = dict(method="ours", k=k, seed=trial, neural=sum(result.cost.values()), aux=aux,
                assigned=result.key, **table.metrics(logits))
    return [subset, ours]


def _baselines(table: work.Table) -> list[dict]:
    n = len(table.y)
    ctx = work.Context(table, torch.arange(n, device=table.y.device))
    full = ctx.evaluate()
    if sum(ctx.linear.values()) >= sum(full.cost.values()):
        raise ValueError("Invalid encoder FLOPs")
    rows = [dict(method="full", k=n, seed=0, neural=sum(full.cost.values()), aux=0,
                 **table.metrics(full.logits)), _localized(ctx)]
    return rows


def _passes(table: work.Table, name: str, split: str, subset_only: bool, selections: dict | None = None) -> list[dict]:
    rows = [] if subset_only else _baselines(table)
    for trial in SEEDS:
        fixed = None if selections is None else selections[trial]
        rows.extend(_quarter(table, trial, bench._seed(name, split, trial), fixed, subset_only))
    return rows


# ---- Separate experiment for many-class tasks: shared label-code wrapper
def _many(name: str, batch: tuple, classes: np.ndarray, subset_only: bool) -> list[dict]:
    split, x, y, q, truth, tr, te = batch
    radix = int(np.ceil(np.sqrt(len(classes))))
    code = np.random.default_rng(42).permutation(len(classes))
    index = np.searchsorted(classes, y)
    totals = []
    selections = {}
    for digit in (code // radix, code % radix):
        target = digit[index].astype(str)
        # The query labels are not needed for decoding or constructing features.
        table = work.Table((split, x, target, q, np.repeat(target[0], len(q)), tr, te))
        if not selections:
            proxy = argparse.Namespace(x=table.x, y=torch.as_tensor(index, device=table.y.device), c=len(classes))
            for trial in SEEDS:
                selections[trial] = work._select(proxy, (len(y) + 3) // 4, bench._seed(name, split, trial), False)

        def probabilities(logits: torch.Tensor) -> dict:
            probs = logits.softmax(1).cpu().numpy()[:, table.order]
            return dict(prob=probs[:, np.searchsorted(table.clf.classes_, digit.astype(str))])

        with patch.object(table, "metrics", probabilities):
            rows = _passes(table, name, split, subset_only, selections)
        if not totals:
            totals = rows
        else:
            for left, right in zip(totals, rows, strict=True):
                for key in ("method", "assigned", "seed", "k"):
                    if left.get(key) != right.get(key):
                        raise ValueError("Inconsistent codes or sampling")
                left["prob"] *= right["prob"]
                left["neural"] += right["neural"]
                left["aux"] += right["aux"]
    for row in totals:
        prob = row.pop("prob")
        row.update(bench.metrics(truth, classes, prob / prob.sum(1, keepdims=True), classes))
    return totals


@torch.no_grad()
def _split(task: dict, batch: tuple, subset_only: bool) -> dict:
    split, x, y, query, truth, tr, te = batch
    name, suite = task["dataset"], task["suite"]
    classes = np.unique(y)
    c = len(classes)
    header = dict(suite=suite, dataset=name, split=split, n=len(y), q=len(query), c=c,
                  row_key=scale._key(suite, name, split, tr, te))
    if c > 100 or c < 2 or not np.isin(truth, classes).all():
        return dict(**header, excluded="unsupported_class_vocabulary")
    if c > 10:
        rows = _many(name, batch, classes, subset_only)
    else:
        rows = _passes(work.Table(batch), name, split, subset_only)
    return dict(**header, rows=rows)


# ---- Interleave folds of large datasets across shards
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--subset-only", action="store_true", help="Only run matched 25% without compensation")
    suite = parser.add_mutually_exclusive_group(required=True)
    suite.add_argument("--talent-root", type=Path, help="Only use this TALENT release, at talent/data")
    suite.add_argument("--arena-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or not 1 <= args.repeats <= 10:
        parser.error("Invalid worker index or repeat count")
    if Path(args.out).name != args.out or args.out in (".", ".."):
        parser.error("Use a new run name")
    dest = RESULTS / args.out
    dest.mkdir(exist_ok=True)
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    sources.Source = Screen
    tasks = _tasks(args.talent_root)
    if args.talent_root:
        if args.talent_root.parts[-2:] != ("talent", "data"):
            parser.error("--talent-root must end in talent/data")
        bench.BENCH = str(args.talent_root.parent.parent)
    with _bounded(), (dest / f"data_{args.shard}.jsonl").open("x") as fp:
        for repeat in range(args.repeats):
            for i, task in enumerate(tasks):
                suite, name = task["suite"], task["dataset"]
                if args.names and name not in args.names:
                    continue
                if repeat and suite == "talent":
                    continue
                if (i + repeat) % args.shards != args.shard:
                    continue
                cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=repeat + 1)
                for batch in scale._tables(cfg, task):
                    if suite == "tabarena" and not batch[0].startswith(f"r{repeat}f"):
                        continue
                    print(suite, name, batch[0], flush=True)
                    try:
                        result = _split(task, batch, args.subset_only)
                        line = json.dumps(result, allow_nan=False)
                    except Exception as exc:
                        traceback.print_exc()
                        line = json.dumps(dict(suite=suite, dataset=name, split=batch[0], error=str(exc)))
                    fp.write(line + "\n")
                    fp.flush()
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
