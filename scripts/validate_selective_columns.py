"""Validate vectorized multiscale gains and profile repeated cell groups on A800.

    CUDA_VISIBLE_DEVICES=0 python scripts/validate_selective_columns.py --name a79_columns

Inspect only the training splits of development tasks. No inference is timed
here. Report separately the number of distinct grouped input values, with and
without a visible target. Neither can be equated to actual wall-time savings.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F

import eval_clf as bench
from _selective_splits import LONGDEV
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._rank_memory import _bounds, _local_counts


# ---- Reference operation from 71c9093
@torch.no_grad()
def _original(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    probes: int = 2048,
) -> tuple[Tensor, Tensor]:
    """Estimate predictive gains by scale and column from internal support probes.

    Returns the best lower-confidence gain over a constant class prior and
    the best over a broad rank window. Both are measured in natural log units.
    Tie groups are never split when evaluating the local class distribution.
    """
    n, d = x.shape
    if n != len(y) or min(d, probes, n) < 1 or classes < 2:
        raise ValueError("Expected a labeled support feature matrix")
    size = min(n // 4, probes)
    if size < 32:
        return x.new_zeros(d), x.new_zeros(d)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=x.device)
    hold, fit = perm[:size], perm[size:]
    labels, observed = y[fit].long(), y[hold].long()
    prior = (torch.bincount(labels, minlength=classes) + 1.) / (len(fit) + classes)
    base = prior[observed]
    # Compare local predictive gains with an equal-prior broad window.
    broad = min(len(fit), max(256, len(fit) // 8))
    tile = max(1, (1 << 22) // (n * classes))
    level, detail = [], []
    for part in x.float().split(tile, dim=1):
        ordered, order = part[fit].T.contiguous().sort()
        left, right = _bounds(ordered, part[hold])
        prefix = F.one_hot(labels[order], classes).cumsum(1, dtype=torch.float32)
        prefix = F.pad(prefix, (0, 0, 1, 0))
        correct = observed[None, :, None].expand(part.size(1), -1, 1)
        score = []
        for width in (8, 32, 128, broad):
            counts, total = _local_counts(ordered, prefix, left, right, width)
            tally = counts.gather(2, correct).squeeze(2)
            score.append(((tally + 4 * base) / (total + 4)).log())
        block = torch.stack(score)
        for target, gains in ((level, block - base.log()), (detail, block[:-1] - block[-1])):
            std, mean = torch.std_mean(gains, dim=-1, correction=0)
            target.append((mean - 2. * std / math.sqrt(size)).amax(0))
    return torch.cat(level), torch.cat(detail)


# ---- Check numerical results before reporting speed
def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _compare(x: Tensor, y: Tensor, c: int, seed: int, reps: int) -> dict:
    methods = {"old": _original, "new": column_scale_gain}
    result, timings = {}, {name: [] for name in methods}
    rng = random.Random(seed)
    for i in range(-1, reps):
        for name in rng.sample(list(methods), len(methods)):
            start = _now()
            result[name] = methods[name](x, y, c, seed)
            elapsed = 1000 * (_now() - start)
            if i >= 0:
                timings[name].append(elapsed)
    stats = {name: np.median(v) for name, v in timings.items()}
    for index, name in enumerate(("level", "detail")):
        a, b = result["old"][index], result["new"][index]
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        if a.argmax() != b.argmax():
            raise ValueError("Unexpected change in the winning column")
        stats[name + "_max_error"] = float((a - b).abs().max())
        stats[name + "_column"] = int(a.argmax())
    return stats


def _cardinality(group: np.ndarray, labels: np.ndarray) -> dict:
    """Compute exact counts after preprocessing, using stable byte equality."""
    numeric = np.array(group, dtype=np.float32, order="C", copy=True)
    numeric[numeric == 0] = 0.  # Collapse signed zero.
    points = np.ascontiguousarray(np.column_stack([numeric, labels]), dtype=np.float32)

    def count(a: np.ndarray) -> int:
        return np.unique(a.view(np.dtype((np.void, a.shape[1] * a.itemsize)))).size

    return dict(unique=count(numeric), labeled=count(points), n=len(points))


@torch.no_grad()
def main() -> None:
    """Report latency by task and input redundancy by column."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--trials", nargs="+", type=int, default=[17, 71, 209, 312, 873])
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or args.reps < 1
            or len(set(args.trials)) != len(args.trials)):
        p.error("Invalid name or timing repetitions")
    output = RESULTS / args.name
    output.mkdir(exist_ok=False)
    samples, cells = [], []
    for name in LONGDEV:
        xtr, ytr = bench._load_talent(name, "train")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = TabICLClassifier(
                model_path=OFFICIAL, allow_auto_download=False, n_estimators=1,
                device="cuda:0", use_amp=False, use_fa3=False, random_state=42,
            ).fit(xtr, ytr)
        (xs, ys), = clf.ensemble_generator_.transform(X=None, mode="train").values()
        x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
        y = torch.as_tensor(ys[0], device=clf.device_)
        grouped = clf.model_.col_embedder.feature_grouping(x[None])[0]
        for trial in args.trials:
            seed = bench._seed(name, 0, trial)
            result = _compare(x, y, clf.n_classes_, seed, args.reps)
            samples.append(dict(dataset=name, trial=trial, n=len(y), d=x.size(1), **result))
        for column, group in enumerate(grouped.transpose(0, 1).cpu().numpy()):
            cells.append(dict(dataset=name, column=column, **_cardinality(group, ys[0])))
        print(name, x.shape, grouped.shape, flush=True)
    data = pd.DataFrame(samples)
    detail = pd.DataFrame(cells)
    detail["rate"] = detail.labeled / detail.n
    summary = data.groupby("dataset").agg(
        old=("old", "median"), new=("new", "median"), n=("n", "first"), d=("d", "first"),
        max_delta=("detail_max_error", "max"), max_level=("level_max_error", "max"),
    )
    extra = detail.groupby("dataset").agg(
        labeled=("rate", "mean"), maximum=("rate", "max"),
        repeated=("rate", lambda a: (a < .5).sum()), very_repeated=("rate", lambda a: (a < .1).sum()),
    )
    summary.join(extra).reset_index().to_csv(output / "summary.csv", mode="x", index=False)
    data.to_csv(output / "pairs.csv", mode="x", index=False)
    detail.to_csv(output / "tables.csv", mode="x", index=False)
    print("DONE", len(data), len(detail), flush=True)


if __name__ == "__main__":
    main()
