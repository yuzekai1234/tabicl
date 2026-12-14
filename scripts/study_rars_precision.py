"""Estimate the reliability of continuous shallow evidence on internal tasks only.

Usage: bash scripts/run_rars_unified.sh rf01 0 8 1 study_rars_precision.py \
    --tag rf01 --protocol paper
Then python scripts/report_rars_reg_rei.py --tag rf01. No test split option.
The 'off' mode supplies all arm weights from raw ICL. 'on' supplies them from
written ICL, 'adaptive' uses each endpoint's own width, and 'matched' compares
a no-write output sharing the written endpoint's weights.
"""

from __future__ import annotations

import argparse
import time
import traceback
from typing import Iterator

import numpy as np
import torch

from _rars_kernel_rei import real_field
from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_kernels import NEIGHBORS
from _rars_reg_model import Frozen, views
from _rars_reg_reader import Evidence, fuse, innovation
from _rars_reg_run import _claim, requested
from _rars_unified import inject
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import gain, reference


# ---- Purely query-local precision estimators
def rules(
    mu: np.ndarray, width: np.ndarray, spread: np.ndarray, read: Evidence,
) -> Iterator[tuple[str, np.ndarray]]:
    """Probe shared noise, view disagreement, short context and heavy tails."""
    k = len(read.order)
    r = read.risk
    s = np.maximum(width, np.finfo(np.float64).eps * max(r, 1.))
    u = read.disagreement
    v = s * (1. + NEIGHBORS / k)
    cap = 1. / (1. + (u / (2. * s))**2)
    err = r*r + u*u
    a = fuse(mu, width, read)[1]
    yield "base", a
    for tag, inflation in (("unit", 1.), ("sqrt", np.sqrt(1.+NEIGHBORS/k)), ("twice", 1.+2.*NEIGHBORS/k)):
        variance = (s * inflation)**2
        yield tag, cap * variance / (variance + err)
    for tag, alpha in (("low", .5), ("high", 2.)):
        yield "noise_" + tag, cap / (1. + alpha * err / v**2)
        yield "split_" + tag, cap / (1. + (r**2 + alpha*u**2) / v**2)
        yield "power_" + tag, cap / (1. + (err / v**2)**alpha)
        yield "disagree_" + tag, a / cap / (1. + alpha * (u / (2.*s))**2)
        # Shared noise floor in the two estimates of squared risk.
        shared = (alpha / (1.+alpha)) * np.minimum(v**2, r**2)
        yield "shared_" + tag, cap * (v**2-shared) / (v**2+err-2.*shared)
        # Excessive conflict may indicate a misspecified endpoint variance.
        gap = (mu - read.refit)**2 / (v**2 + err)
        yield "tail_" + tag, a / (1. + gap / alpha)
        yield "inverse_" + tag, a * (1. + gap / alpha) / (1. + a * gap / alpha)
        yield "conflict_" + tag, a / np.sqrt(1. + (np.maximum(0., gap-1.) / alpha)**2)
        yield "spread_" + tag, cap / (1. + err / (v**2 + alpha * spread**2))
        yield "attenuate_" + tag, cap / (1. + (err + alpha * spread**2) / v**2)
        yield "robust_" + tag, cap / (1. + (err + alpha * np.maximum(0., u**2-r**2)) / v**2)
    yield "plain", 1. / (1. + err / v**2)
    yield "prior", 1. / (1. + (r/v)**2)
    yield "pooled", 1. / (1. + (r/v)**2 + (u/s)**2)


def _state(
    engine: Frozen, table: Table, ids: np.ndarray, read: Evidence, count: int,
) -> dict:
    amp = gain(table, ids, read)
    results = {}
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        z = read.coordinates(view.mean, view.scale)
        d = inject(ctx.hidden[0], real_field(z, read.order, 2.*amp, .5), lam=8.)[None]
        previous = amp * innovation(ctx.hidden, z, read.order)[0]
        for name, shift in (("off", None), ("old", previous), ("on", d)):
            results.setdefault(name, []).append(ctx.statistics(shift))
    values = {}
    for key, data in results.items():
        mu = np.array([x for x, _ in data])
        std = np.sqrt(np.mean([s**2 for _, s in data], axis=0))
        values[key] = (mu.mean(0), std, mu.std(0))
    return values


@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, digest = inputs(task)
    ids, read, _, _ = recover(table, digest, task, trial)
    stats = _state(engine, table, ids, read, requested(task, protocol))
    old = reference(task, protocol, trial, digest)
    assert np.array_equal(ids, old.ids)
    for endpoint, key, late in (("off", "subset", "late_only"), ("old", "write_only", "ours")):
        mu, sd, _ = stats[endpoint]
        assert np.array_equal(mu, old.means[key])
        assert np.array_equal(fuse(mu, sd, read)[0], old.means[late])
    before, after = stats["off"][0], stats["on"][0]
    results = {}
    for mode, p, q in (("off", "off", "on"), ("on", "on", "on"), ("adaptive", "on", "on"),
                       ("matched", "on", "off"), ("late", "off", "off")):
        donor, width, _ = stats[p]
        a = fuse(donor, width, read)[1]
        results[mode+"/off"] = before + a*(read.refit - before)
        if mode == "adaptive":
            results[mode+"/off"] = old.means["late_only"]
        results[mode+"/old"] = old.means["ours"]
        for rule, alpha in rules(*stats[p], read):
            assert np.all((alpha >= 0.) & (alpha <= 1. + 1.e-12))
            results[mode+"/"+rule] = stats[q][0] + alpha*(read.refit-stats[q][0])
    truth = outcomes(task)
    scores = {name: score(val, truth) for name, val in results.items()}
    saved = {k: [torch.from_numpy(a) for a in vs] for k, vs in stats.items()}
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y), protocol=protocol,
                state=saved, digest=digest, diagnostics=dict(risk=read.risk, k=len(ids), q=len(after)))


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.isidentifier():
        raise ValueError(args.tag)
    torch.set_num_threads(3)
    engine = Frozen()
    errors = 0
    for task, trial in schedule(["internal"], tuple(args.trials)):
        path = result_path(ROOT / args.tag, task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.time()
            try:
                result = _evaluate(engine, task, trial, args.protocol)
                atomic(result, path)
                print(task.suite, task.name, trial, round(time.time() - start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
                if errors >= 2:
                    break
    if errors:
        raise RuntimeError("Review failed jobs")


if __name__ == "__main__":
    main()
