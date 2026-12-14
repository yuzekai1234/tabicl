"""Independently replay every original full reference with the paper's FP32 operation order.

    bash scripts/run_rars_value_full.sh check00 4 4

The first replay turns each native digit into probabilities before permutation
and multiplication as in compare_selective_paper.py. The parallel logit sum
is mathematically equivalent. Either can break a floating-point tie. Preserve
both scores and the maximum probability deviation. A duplicate flag uses
only exact rows in the preprocessed model input. It never affects prediction.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings

import numpy as np
import torch
from torch import Tensor

from compare_selective_paper import _bounded, bench, work
from study_rars_value import BASE, fingerprint, load_split, manifest, restricted


# ---- Recreate original ordering without reusing any full predictions
def reference(views: list, labels: Tensor) -> tuple[np.ndarray, Tensor, int]:
    """Preserve the original native probability order on both one- and two-digit tasks."""
    rows = torch.arange(len(labels), device=labels.device)
    cost, product, logits = 0, None, None
    for table, mapping in views:
        value = work.Context(table, rows).evaluate()
        cost += sum(value.cost.values())
        head = value.logits
        probs = head.softmax(1).cpu().numpy()[:, table.order]
        rank = np.argsort(table.order)[mapping.cpu().numpy()]
        field = probs[:, rank] if len(views) > 1 else probs
        if product is None:
            product = field
            logits = head[:, mapping]
        else:
            product *= field
            logits = logits + head[:, mapping]
    if len(views) > 1:
        product = product / product.sum(1, keepdims=True)
    if not np.isfinite(product).all():
        raise ValueError("Invalid product")
    return product, logits, int(cost)


def novelty(train: Tensor, query: Tensor) -> np.ndarray:
    """True for queries unequal to every realized training feature vector."""
    a, b = [np.ascontiguousarray(v.cpu().numpy() + 0.) for v in (train, query)]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite prepared features")
    cell = np.dtype((np.void, a.dtype.itemsize * a.shape[1]))
    return ~np.isin(b.view(cell).ravel(), a.view(cell).ravel())


def replay(idx: int, task: dict, j: int) -> dict:
    """Score after the uncached pass. The auxiliary equality check is label independent."""
    meta, views, labels, classes, truth = load_split(idx, task, j)
    with restricted(len(labels) + len(truth) >= 60000):
        product, logits, cost = reference(views, labels)
    logprob = logits.softmax(1).cpu().numpy()
    comparison = product.argmax(1) != logprob.argmax(1)
    other = np.partition(logprob, -2, axis=1)[:, -2:]
    margin = (other[:, 1] - other[:, 0])[comparison]
    novel = novelty(views[0][0].x, views[0][0].query)
    exact = bench.metrics(truth, classes, product, classes)
    alternative = bench.metrics(truth, classes, logprob, classes)
    path = BASE / "original" / f"{idx}.pt"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(prob=torch.as_tensor(product), novel=torch.as_tensor(novel)), tmp)
        os.link(tmp, path)
        tmp.unlink()
    return dict(**meta, product=exact, logit=alternative, assignment=fingerprint(logits), full_cost=cost,
                mismatch=int(comparison.sum()), max_margin=float(margin.max(initial=0.)),
                max_change=float(np.abs(product-logprob).max()), novel=int(novel.sum()))


@torch.no_grad()
def main() -> None:
    """Write all replays to a new isolated review folder per worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    tasks = manifest()
    dest = BASE / "original"
    dest.mkdir(parents=True, exist_ok=True)
    with _bounded():
        for idx in (args.indices or list(range(len(tasks))))[args.worker::args.count]:
            target = dest / f"{idx}.json"
            if target.exists():
                continue
            start = time.monotonic()
            try:
                row = replay(idx, *tasks[idx])
                result = json.dumps(row, allow_nan=False)
                with target.open("x") as f:
                    f.write(result)
                print(idx, row["dataset"], row["mismatch"], row["max_change"], time.monotonic() - start, flush=True)
            except Exception:
                print("failed", idx, flush=True)
                traceback.print_exc()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
