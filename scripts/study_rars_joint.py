"""Locked joint-class RARS benchmark. Run on A800 after activating tabicl.

    bash scripts/run_rars_joint.sh confirm final 16

This worker writes split-level records. See report_rars_joint.py for checks and accounting.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import traceback
import warnings

import numpy as np
import torch
from torch import Tensor

import _rars_joint as joint
from _rars_thin import thin
import compare_selective_paper as paper
from compare_selective_paper import work, bench, scale, _bounded


# ---- Keep output local to this checkout, never change the reference deployment
ROOT = Path(__file__).resolve().parents[1]
TALENT = Path("/data/yzk/tabicl/_tmp_scripts/paper250115/talent/data")
ARENA = bench.BENCH


def _views(x, y: np.ndarray, q, classes: np.ndarray) -> list[tuple]:
    c = len(classes)
    index = np.searchsorted(classes, y)
    if c <= 10:
        digits = [np.arange(c)]
    else:
        code = np.random.default_rng(42).permutation(c)
        radix = int(np.ceil(np.sqrt(c)))
        digits = [code // radix, code % radix]
    views = []
    for d in digits:
        target = y if c <= 10 else d[index].astype(str)
        table = work.Table(("input", x, target, q, np.repeat(target[0], len(q))))
        order = table.order if c <= 10 else table.order[np.searchsorted(table.clf.classes_, d.astype(str))]
        mapping = torch.as_tensor(order, device="cuda", dtype=torch.long)
        assert torch.equal(table.y.long(), mapping[index])
        views.append((table, mapping))
    return views


def _marginal(logits: Tensor, mapping: Tensor, c: int) -> Tensor:
    p = logits.softmax(1)
    return p.new_zeros(len(p), c).index_add_(1, mapping, p).clamp_min(1.e-12).log()


def _predict(views: list, labels: Tensor, c: int, name: str, split: str):
    table = views[0][0]
    n, k = len(labels), (len(labels) + 3) // 4
    query, common = joint.bank(table.x, labels, table.query, c)
    # Charge the independent full reference bank to every random draw.
    for trial in paper.SEEDS:
        seed = bench._seed(name, split, trial)
        proxy = table if c <= 10 else argparse.Namespace(x=table.x, y=labels, c=c)
        base, select = work._select(proxy, k, seed, True)
        ids, swap = thin(table.x, labels, base, seed)
        logits, bill, weights = joint.read_joint(table.x, labels, ids, c, query)
        costs = Counter(vars(common)) + Counter(vars(bill))
        costs["selection"] = swap + select["total"].get("matmul", 0)
        outputs = Counter()
        for t, mapping in views:
            ctx = work.Context(t, ids)
            shift, _ = work._prevalence(t, ids)
            raw = ctx.evaluate()
            costs["neural"] += sum(raw.cost.values())
            src, sparse, reader = paper.sources.prepare(t, ids, seed, "sparse")
            delta, charge = work._write(ctx, sparse, src.order, "resolution")
            costs["reader"] += reader["total"].get("matmul", 0)
            costs["write"] += charge["total"].get("matmul", 0)
            costs["other_solve"] += sum(x["total"].get("solve", 0) for x in (reader, charge))
            updated = ctx.evaluate(delta)
            outputs["raw"] += raw.logits[:, mapping]
            outputs["prior"] += (raw.logits + shift)[:, mapping]
            outputs["write"] += (updated.logits + shift)[:, mapping]
            outputs["sparse"] += sparse[k:, mapping]
            outputs["digit"] += _marginal(logits, mapping, t.c)[:, mapping]

        # Give each encoded coordinate a quarter of joint-class evidence.
        # For native heads the marginal and the joint are the same up to a row constant.
        w = .25 * len(views)
        deep, sparse = outputs["write"], outputs["sparse"]
        def combine(d: Tensor, j: Tensor) -> Tensor:
            return (.75 - w) * d + .25 * sparse + w * j

        arms = dict(raw=outputs["raw"], corrected=outputs["prior"], sparse_only=.75 * deep + .25 * sparse,
                    joint_only=logits, late=combine(outputs["prior"], logits),
                    marginal=combine(deep, outputs["digit"]), proposed=combine(deep, logits))
        yield dict(seed=trial, assigned=raw.key, base=work._hash(base), k=k, weights=weights, **costs), arms


# ---- No test outcomes enter views, selection, calibration or model forwarding
@torch.no_grad()
def _split(task: dict, batch: tuple) -> dict:
    split, x, y, q, truth, tr, te = batch
    name, suite = task["dataset"], task["suite"]
    classes, labels = np.unique(y, return_inverse=True)
    views = _views(x, y, q, classes)
    rows = []
    for record, outputs in _predict(views, torch.as_tensor(labels, device="cuda"), len(classes), name, split):
        metrics = {}
        for key, logits in outputs.items():
            prob = logits.softmax(1).cpu().numpy()
            metrics[key] = bench.metrics(truth, classes, prob, classes)
        rows.append(dict(**record, metrics=metrics))
    return dict(suite=suite, dataset=name, split=split, n=len(y), q=len(q), c=len(classes), d=x.shape[1],
                row_key=scale._key(suite, name, split, tr, te), rows=rows)


def main() -> None:
    """Assign each official split to one worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("mode", choices=("final",))
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    paper.sources.Source = paper.Screen
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    dest = ROOT / "results" / args.out
    tasks = sorted(paper._tasks(None) + paper._tasks(TALENT), key=lambda t: -t["size"])
    with _bounded(), (dest / f"part_{args.shard}.jsonl").open("x") as fp:
        # Rotate the fold assignment for each table to avoid a large-table tail on one worker.
        jobs = list(enumerate(tasks))
        offset = (args.shard // 4) * 6
        for i, task in jobs[offset:] + jobs[:offset]:
            suite, name = task["suite"], task["dataset"]
            bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
            cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
            if suite == "talent" and i % args.shards != args.shard:
                continue
            for j, batch in enumerate(scale._tables(cfg, task)):
                if (i + j) % args.shards != args.shard:
                    continue
                start = time.time()
                print("begin", name, batch[0], flush=True)
                try:
                    result = _split(task, batch)
                    line = json.dumps(result, allow_nan=False)
                except Exception as exc:
                    traceback.print_exc()
                    line = json.dumps(dict(suite=suite, dataset=name, split=batch[0], error=str(exc)))
                fp.write(line + "\n")
                fp.flush()
                torch.cuda.empty_cache()
                print("done", name, round(time.time()-start, 2), flush=True)


if __name__ == "__main__":
    main()
