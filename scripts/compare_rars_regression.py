"""Matched-support RARS regression on A800, including the self-contained predictor.

    PYTHONPATH=src:.:scripts python scripts/compare_rars_regression.py --out frozen_regression

Use the same --out as run_rars_reference.py. Import predict_rars for a
single table without any ablation, baseline or benchmark calls. Nothing in
this file can read labels of the requested query rows.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterator

import catboost
import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, Table, Task, seed_for
from _rars_reg_model import Frozen, select_rows, stages, views
from _rars_reg_reader import Evidence, evidence, fuse, innovation
from _rars_reg_run import Prediction, arguments, requested, run


# ---- One fixed intervention for all datasets and ensemble sizes
GAIN = .5
RISK_SCALE = .025
SOURCES = (
    "_rars_reg_kernels.py", "_rars_reg_sources.py", "_rars_reg_reader.py",
    "_selective_shallow_flops.py", "compare_rars_regression.py",
)


def _reader_bills(read: Evidence) -> tuple[int, int]:
    omitted = read.costs["omitted"]["matmul"] + read.costs["calibration"]["matmul"]
    return omitted, omitted + read.costs["refit"]["matmul"]


def _predict(
    engine: Frozen,
    table: Table,
    ids: np.ndarray,
    read: Evidence,
    count: int,
    controls: bool,
) -> Prediction:
    """Perform one written ICL pass per view. Run unwritten controls only if requested."""
    base, update = Counter(), Counter()
    features, written, direct = [], [], []
    # A nearly deterministic reader already fixes most of the answer. Keep the
    # frozen representation close to its native location in that regime.
    scale = table.y[ids].std() or 1.
    gain = -GAIN * np.expm1(-read.risk / (RISK_SCALE * scale))
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        features.append(view.x.size(1))
        base.update(stages(ctx.bill))
        z = read.coordinates(view.mean, view.scale)
        delta, cost = innovation(ctx.hidden, z, read.order)
        update.update(cost)
        written.append(ctx.statistics(float(gain) * delta))
        if controls:
            # Same exact tensor, preprocessing, ordering, y embedding and prefix.
            direct.append(ctx.statistics())
        del ctx, delta

    def aggregate(rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean([p for p, _ in rows], axis=0)
        width = np.sqrt(np.mean([s ** 2 for _, s in rows], axis=0))
        return mean, width

    prior_charge, reader_charge = _reader_bills(read)
    early, spread = aggregate(written)
    ours, weight = fuse(early, spread, read)
    means = dict(ours=ours)
    bills = dict(ours=dict(**base, reader=reader_charge, write=update["matmul"]))
    if controls:
        raw, raw_sd = aggregate(direct)
        late, _ = fuse(raw, raw_sd, read)
        no_refit, _ = fuse(early, spread, read, refit=False)
        prior_fusion = prior_charge + read.costs["diagnostic"]["matmul"]
        # The fixed-weight contrast uses weights from ours. Charge that pass
        # too: it is a paired diagnostic rather than a deployable alternative.
        fixed = raw + weight * (read.refit - raw)
        matched = dict(bills["ours"])
        matched["extra_icl"] = base["icl"] + base["decoder"]
        means.update(subset=raw, prior=read.scores[len(ids):].cpu().numpy(), reader=read.refit,
                     write_only=early, late_only=late, matched=fixed, no_refit=no_refit)
        bills.update(subset=dict(base), prior=dict(reader=prior_charge), reader=dict(reader=reader_charge),
                     write_only=dict(**base, reader=prior_charge, write=update["matmul"]),
                     no_refit=dict(**base, reader=prior_fusion, write=update["matmul"]),
                     late_only=dict(**base, reader=reader_charge), matched=matched)
        for fraction in (25, 50, 75):
            name = f"blend{fraction}"
            means[name] = raw + (read.refit - raw) * (fraction / 100.)
            bills[name] = bills["late_only"].copy()
    notes = dict(risk=read.risk, gain=float(gain), weight=float(weight.mean()), weight_sd=float(weight.std()),
                 coefficients=read.weights, reader=read.costs, write=dict(update))
    return Prediction(ids, means, bills, features, notes)


def predict_rars(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    *,
    seed: int = 17,
    n_estimators: int = 1,
    engine: Frozen | None = None,
) -> np.ndarray:
    """Return frozen query means in the input target units.

    Parameters
    ----------
    x : pandas.DataFrame
        Training rows with numeric or categorical columns. At least 13 rows.
    y : numpy.ndarray
        Finite, one-dimensional labels in the same order.
    query : pandas.DataFrame
        Unlabeled rows with matching columns.
    seed : int
        Actual draw seed. For benchmark replay use seed_for(name, split, trial).
    n_estimators : int
        Number of native ensemble configurations requested.
    engine : Frozen, optional
        Reuse a loaded immutable model across independent training tables.

    Returns
    -------
    numpy.ndarray
        One prediction per row of query, in original order.
    """
    table = Table(x, np.asarray(y, dtype=np.float64), query)
    frozen = Frozen() if engine is None else engine
    ids = select_rows(table.y, (len(table.y) + 3) // 4, seed)
    read = evidence(table, ids, seed)
    return _predict(frozen, table, ids, read, n_estimators, controls=False).means["ours"]


# ---- Benchmark driver. Each sampling trial gets a separate bill and score.
def quarter(
    engine: Frozen,
    table: Table,
    task: Task,
    part: str,
    protocols: list[str],
    *,
    denominator: int = 4,
    selection: str = "strata",
) -> Iterator[tuple[str, Prediction]]:
    """Use a single ordered support for every arm and every view in one trial."""
    trial = int(part)
    seed = seed_for(task.name, task.split, trial)
    k = (len(table.y) + denominator - 1) // denominator
    ids = select_rows(table.y, k, seed, selection)
    read = evidence(table, ids, seed, compare_prior=True)
    for protocol in protocols:
        result = _predict(engine, table, ids, read, requested(task, protocol), controls=True)
        result.diagnostics.update(seed=seed, trial=trial)
        yield protocol, result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    run(args, tuple(map(str, args.seeds)), quarter, SOURCES,
        dict(gain=GAIN, risk_scale=RISK_SCALE, denominator=4, selection="strata", catboost=catboost.__version__))
