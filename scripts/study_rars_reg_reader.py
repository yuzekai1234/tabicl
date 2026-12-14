"""Matched reader ablations for the RARS regression study on A800.

    python scripts/study_rars_reg_reader.py --out reg_notree --reader no_tree --protocols single
    python scripts/study_rars_reg_reader.py --out reg_blocks --reader blocks

Both variants use the original folds and frozen write / fusion equations.
no_tree removes the four tree estimates only. blocks also routes local
estimates to overlapping intervals and adds kernels on train-defined ranks.
Neither variant modifies the locked primary predictor.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
import math
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from _rars_reg_data import SEEDS, Table, Task, seed_for
from _rars_reg_kernels import MAX_DIM, _metrics, _nearby, _square_dist, local_scores
from _rars_reg_model import Frozen, select_rows
from _rars_reg_reader import Evidence, _combine
from _rars_reg_run import Prediction, arguments, requested, run
from _rars_reg_sources import _design, _features, _global_scores, _ordered
from _selective_shallow_flops import ReaderMeter
from compare_rars_regression import GAIN, RISK_SCALE, SOURCES, _predict


# ---- Routes depend on fitted rows only
# Development sweep 512/1024/1536/2048. Charge each actual, overlapping block.
BLOCK_SIZE = 2048
RANK_KERNELS = (("broad", .08, .005), ("medium", 1., .02), ("short", 4., .001))
VARIANTS = ("no_tree", "blocks")
READER_SOURCES = SOURCES + ("study_rars_reg_reader.py",)


def _routes(x: Tensor, q: Tensor, direction: Tensor, size: int = BLOCK_SIZE) -> Iterator[tuple[Tensor, Tensor]]:
    """Group destinations without a scan of all queries for each training block."""
    n = len(x)
    if n <= 1.35 * size:
        yield torch.arange(n, device=x.device), torch.arange(len(q), device=q.device)
        return
    values, index = (x @ direction).sort(stable=True)
    count = math.ceil(n / size)
    cuts = torch.arange(1, count, device=x.device) * n // count
    routes = torch.searchsorted(values[cuts], q @ direction)
    ids = routes.argsort(stable=True)
    sizes = torch.bincount(routes, minlength=count).tolist()
    margin = int(.15 * n / count)
    for i, target in enumerate(ids.split(sizes)):
        if len(target):
            start = max(0, i * n // count - margin)
            stop = min(n, (i + 1) * n // count + margin)
            yield index[start:stop], target


def _coordinates(x: Tensor, q: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    """Weighted empirical mid-ranks, including unseen values and duplicate atoms."""
    grid = x.T.contiguous().sort(dim=1).values.contiguous()
    values = torch.cat((x, q)).T.contiguous()
    lower = torch.searchsorted(grid, values)
    upper = torch.searchsorted(grid, values, right=True)
    relative = (scale / scale.mean().clamp_min(1e-10)).clamp(.05, 50.)
    ranks = ((lower + upper).double() / len(x)).T.contiguous() * relative
    return ranks[:len(x)], ranks[len(x):]


# ---- Six bounded kernel solves and two nearest-neighbor searches per occupied block
def _smooth(y: Tensor, train: Tensor, query: Tensor, penalty: float, work: Counter) -> Tensor:
    train.diagonal().add_(penalty)
    mean = y.mean()
    alpha = torch.cholesky_solve((y - mean)[:, None], torch.linalg.cholesky(train)).flatten()
    work["triangular"] += 2 * len(y) ** 2
    return mean + query @ alpha


def _geometry(x: Tensor, y: Tensor, q: Tensor, seed: int, work: Counter) -> dict[str, Tensor]:
    """Limit the width, route once, and share each block across all geometric sources."""
    if x.size(1) > MAX_DIM:
        weight = ((x - x.mean(0)).T @ y).abs() / x.std(0, correction=0).clamp_min(1e-6)
        ids = weight.argsort(stable=True, descending=True)[:MAX_DIM]
        x, q = x[:, ids], q[:, ids]
    x, q, y = x.double(), q.double(), y.double()
    transforms, direction = _metrics(x, y, seed, work)
    scale = transforms[1].square().sum(1).clamp_min(1e-5).sqrt()
    ox, oq = _coordinates(x, q, scale)
    maps = {}
    for step in (1, 3):
        a, b = x @ transforms[step - 1], q @ transforms[step - 1]
        maps[step] = a, b, (2. * a.var(0, correction=0).sum()).clamp_min(1e-10)

    out = {}
    for train, query in _routes(x, q, direction):
        yt = y[train]
        part = _nearby(x[train], yt, q[query], weighted=False)
        other = _nearby(x[train] * scale, yt, q[query] * scale, weighted=True)
        part.update({f"weighted_{k}": v for k, v in other.items()})
        for step, (a, b, width) in maps.items():
            u = a[train]
            dist = _square_dist(u, u) / width
            test = _square_dist(b[query], u) / width
            part[f"gaussian{step}"] = _smooth(yt, (-dist).exp(), (-test).exp(), .001, work)
            if step == 3:
                part["laplace3"] = _smooth(yt, (-.4 * dist.sqrt()).exp(), (-.4 * test.sqrt()).exp(), .001, work)
        # This distance is not a GEMM. Account for one subtraction, one
        # absolute value and one addition per coordinate in a separate column.
        u = ox[train]
        dist = torch.cdist(u, u, p=1.)
        test = torch.cdist(oq[query], u, p=1.)
        work["l1"] += 3 * (dist.numel() + test.numel()) * u.size(1)
        width = dist.mean().clamp_min(1e-7)
        for key, rate, penalty in RANK_KERNELS:
            gram = (-rate * dist / width).exp()
            probe = (-rate * test / width).exp()
            part["rank_" + key] = _smooth(yt, gram, probe, penalty, work)
        for key, values in part.items():
            if key not in out:
                out[key] = x.new_empty(len(q))
            out[key][query] = values
    return out


# ---- Reuse the exact primary calibration, readout and one-pass deep intervention
def _source(
    table: Table,
    train: np.ndarray,
    recipients: np.ndarray,
    seed: int,
    reader: str,
    device: str,
) -> tuple[dict[str, Tensor], dict[str, int]]:
    x, q, ncat = _features(table, train, recipients)
    center, scale = table.y[train].mean(), table.y[train].std() or 1.
    standardized = ((table.y[train] - center) / scale).astype(np.float32)
    work = Counter()
    meter = ReaderMeter()
    with meter.phase("prepare"):
        a, b, y = (torch.tensor(v, device=device) for v in (x, q, standardized))
        design, dest = _design(a, b, ncat)
        out = _global_scores(design, dest, y, torch.cat((a, b)), scale)
        out.update(_ordered(a, b, y, seed))
        geometry = local_scores if reader == "no_tree" else _geometry
        out.update(geometry(design, y, dest, seed, work))
    if not all(v.shape == (len(q),) and torch.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid reader output")
    work.update(meter.report()["total"])
    return {k: v.double() * scale + center for k, v in out.items()}, dict(work)


@torch.no_grad()
def read(
    table: Table,
    ids: np.ndarray,
    seed: int,
    reader: str = "blocks",
    device: str = "cuda",
    controls: bool = False,
) -> Evidence:
    """Return evidence for fixed support ids without fitting either tree ensemble."""
    n, k = len(table.y), len(ids)
    if (reader not in VARIANTS or k < 4 or n - k < 4 or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= n or len(np.unique(ids)) != k):
        raise ValueError("Invalid variant or training split")
    omitted = np.setdiff1d(np.arange(n), ids)
    prior, partial_work = _source(table, omitted, ids, seed, reader, device)
    final, full_work = _source(table, np.arange(n), ids[:0], seed, reader, device)
    if prior.keys() != final.keys():
        raise ValueError("Different source sets")
    y = torch.as_tensor(table.y[ids], dtype=torch.float64, device=device)
    order = torch.as_tensor(np.random.default_rng(seed + 143).permutation(k), device=device)
    meter = ReaderMeter()
    with meter.phase("calibrate"):
        candidates = torch.stack(list(prior.values()), 1)
        scores, w = _combine(candidates, y, order)
        risk = (scores[:k] - y).square().mean().sqrt()
    disagreement = None
    if controls:
        with meter.phase("query"):
            disagreement = ((candidates[k:] - scores[k:, None]).square() @ w).sqrt().cpu().numpy()
    with meter.phase("output"):
        matrix = torch.stack([final[key] for key in prior], 1)
        mean = matrix @ w
        spread = ((matrix - mean[:, None]).square() @ w).sqrt()
    stages = meter.report()["stages"]
    cost = Counter(full_work)
    cost.update(stages["output"])
    costs = dict(omitted=partial_work, refit=dict(cost), calibration=dict(stages["calibrate"]),
                 diagnostic=dict(stages.get("query", {})))
    return Evidence(scores, order, mean.cpu().numpy(), spread.cpu().numpy(), float(risk),
                    dict(zip(prior, w.tolist())), costs, disagreement)


def predict_blocks(
    engine: Frozen,
    table: Table,
    seed: int = 17,
    n_estimators: int = 1,
) -> np.ndarray:
    """Predict with fixed-size search blocks, without any control inference."""
    ids = select_rows(table.y, (len(table.y) + 3) // 4, seed)
    features = read(table, ids, seed)
    return _predict(engine, table, ids, features, n_estimators, controls=False).means["ours"]


def trial(
    engine: Frozen,
    table: Table,
    task: Task,
    part: str,
    protocols: list[str],
    *,
    reader: str,
) -> Iterator[tuple[str, Prediction]]:
    """Use the exact index draw from the 25% primary comparison."""
    seed = seed_for(task.name, task.split, int(part))
    ids = select_rows(table.y, (len(table.y) + 3) // 4, seed)
    features = read(table, ids, seed, reader, controls=True)
    for protocol in protocols:
        result = _predict(engine, table, ids, features, requested(task, protocol), controls=True)
        result.diagnostics.update(seed=seed, trial=int(part))
        yield protocol, result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--reader", required=True, choices=VARIANTS)
    args = parser.parse_args()
    config = dict(gain=GAIN, risk_scale=RISK_SCALE, denominator=4, selection="strata",
                  reader=args.reader, block_size=BLOCK_SIZE if args.reader == "blocks" else None)
    run(args, tuple(map(str, SEEDS)), partial(trial, reader=args.reader), READER_SOURCES, config)
