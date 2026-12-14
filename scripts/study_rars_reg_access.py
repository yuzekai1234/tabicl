"""Vary only which rows the shallow reader can use on A800.

    python scripts/study_rars_reg_access.py --out read25 --access 25

The deep set A is always the primary 25% draw. In the smallest arm there
are no omitted labels available after selection. Two cross-fitted banks make
this possible without self-targets. Use exactly this schedule at every dose,
including 100%. Keep the original primary recipe and its ranking separate.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
from typing import Iterator

import catboost
import numpy as np
import torch

from _rars_reg_data import SEEDS, Table, Task, digest_ids, seed_for
from _rars_reg_model import Frozen, select_rows
from _rars_reg_reader import Evidence, _weights
from _rars_reg_run import Prediction, arguments, requested, run
from _rars_reg_sources import evaluate_sources
from _selective_shallow_flops import ReaderMeter
from compare_rars_regression import GAIN, RISK_SCALE, SOURCES, _predict


# ---- Deep support is unchanged. Extra rows are one common random prefix.
ACCESS = (25, 50, 100)
ACCESS_SOURCES = SOURCES + ("study_rars_reg_access.py",)


def visible_rows(n: int, ids: np.ndarray, seed: int, access: int) -> np.ndarray:
    """Select a nested, ordered set including every deep row."""
    if (access not in ACCESS or len(ids) != (n + 3) // 4 or ids.ndim != 1 or ids.dtype.kind not in "iu"
            or not (ids[1:] > ids[:-1]).all() or ids.min() < 0 or ids.max() >= n):
        raise ValueError("Invalid read budget or support")
    others = np.setdiff1d(np.arange(n), ids)
    count = (n * access + 99) // 100
    extra = np.random.default_rng(seed + 1217).permutation(others)[:count - len(ids)]
    return np.sort(np.concatenate((ids, extra)))


def limit_table(table: Table, ids: np.ndarray, seed: int, access: int) -> tuple[Table, np.ndarray, np.ndarray]:
    """Remove every inaccessible row before constructing any estimator or scaler."""
    rows = visible_rows(len(table.y), ids, seed, access)
    x = table.x.iloc[rows].reset_index(drop=True)
    return Table(x, table.y[rows], table.query), np.searchsorted(rows, ids), rows


# ---- Both banks use the same partition at each dose
@torch.no_grad()
def read_access(
    table: Table,
    ids: np.ndarray,
    seed: int,
    device: str = "cuda",
) -> Evidence:
    """Apply two-stage cross-fitting to the already restricted table.

    For each half of A, split the OTHER half into fit and calibration rows.
    Only the fit set grows as access increases. Average weights across halves
    for the single final refit. This keeps both target isolation and the
    calibration sample size identical across all read budgets.
    """
    k, n = len(ids), len(table.y)
    if k < 16 or k > n or not np.array_equal(ids, np.unique(ids)) or ids.min() < 0 or ids.max() >= n:
        raise ValueError("Need at least 16 distinct sorted deep rows")
    extra = np.setdiff1d(np.arange(n), ids)
    order = np.random.default_rng(seed + 143).permutation(k)
    first, second = np.array_split(order, 2)
    y = torch.as_tensor(table.y[ids], dtype=torch.float64, device=device)
    scores = torch.empty(k + len(table.query), dtype=torch.float64, device=device)
    meter = ReaderMeter()
    partial_cost = Counter()
    keys, weights, queries = (), [], []
    for held, opposite in ((first, second), (second, first)):
        fit, calibration = np.array_split(opposite, 2)
        train = np.sort(np.concatenate((ids[fit], extra)))
        probe = ids[np.concatenate((calibration, held))]
        sources, costs = evaluate_sources(table, train, probe, seed, device)
        partial_cost.update(costs)
        if keys and keys != tuple(sources):
            raise ValueError("Inconsistent reader columns")
        keys = tuple(sources)
        with meter.phase("calibrate"):
            matrix = torch.stack(list(sources.values()), 1)
            cal, target, query = matrix.split((len(calibration), len(held), len(table.query)))
            w = _weights(cal, y[calibration])
            scores[held] = target @ w
            weights.append(w)
            queries.append(query)

    with meter.phase("calibrate"):
        scores[k:] = .5 * (queries[0] @ weights[0] + queries[1] @ weights[1])
        risk = (scores[:k] - y).square().mean().sqrt()
        w = .5 * (weights[0] + weights[1])
    # Used only by the no-refit control. Include between-bank variation.
    with meter.phase("query"):
        var = [(q - scores[k:, None]).square() @ a for q, a in zip(queries, weights, strict=True)]
        prior_sd = (.5 * (var[0] + var[1])).sqrt().cpu().numpy()
    final, costs = evaluate_sources(table, np.arange(n), ids[:0], seed, device)
    if tuple(final) != keys:
        raise ValueError("Incompatible refit")
    with meter.phase("output"):
        matrix = torch.stack(list(final.values()), 1)
        mean = matrix @ w
        spread = ((matrix - mean[:, None]).square() @ w).sqrt()
    stages = meter.report()["stages"]
    refit_cost = Counter(costs)
    refit_cost.update(stages["output"])
    bill = dict(omitted=dict(partial_cost), calibration=dict(stages["calibrate"]),
                refit=dict(refit_cost), diagnostic=dict(stages["query"]))
    return Evidence(scores, torch.as_tensor(order, device=device), mean.cpu().numpy(), spread.cpu().numpy(),
                    float(risk), dict(zip(keys, w.tolist())), bill, prior_sd)


# ---- Use the exact primary deep prefix, controls and billing
def trial(
    engine: Frozen,
    table: Table,
    task: Task,
    part: str,
    protocols: list[str],
    *,
    access: int,
) -> Iterator[tuple[str, Prediction]]:
    """Predict on an explicitly restricted table and preserve original index provenance."""
    seed = seed_for(task.name, task.split, int(part))
    ids = select_rows(table.y, (len(table.y) + 3) // 4, seed)
    limited, local, rows = limit_table(table, ids, seed, access)
    features = read_access(limited, local, seed)
    for protocol in protocols:
        result = _predict(engine, limited, local, features, requested(task, protocol), controls=True)
        result.ids = rows[result.ids]
        result.diagnostics.update(seed=seed, trial=int(part), visible=len(rows), visible_sha=digest_ids(rows))
        yield protocol, result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--access", type=int, choices=ACCESS, required=True, help="Percent seen after row selection")
    args = parser.parse_args()
    config = dict(gain=GAIN, risk_scale=RISK_SCALE, denominator=4, selection="strata",
                  access=args.access, catboost=catboost.__version__)
    run(args, tuple(map(str, SEEDS)), partial(trial, access=args.access), ACCESS_SOURCES, config)
