"""Calibrate on a strict subset of the retained regression context, on A800 only.

    bash scripts/run_rars_unified.sh rinner1 4 4 1 study_rars_reg_inner_context.py --tag rinner1
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import pandas as pd
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, stages, views
from torch import Tensor
from _rars_reg_run import _claim, requested
import _rars_inner_context as inner
from _rars_reg_reader import Evidence, _combine
from study_rars_value import phase
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- A new read-only validation table. No original query features, full refits or true held-out labels.
def estimate(
    engine: Frozen,
    x: pd.DataFrame,
    selected_y: np.ndarray,
    basis: Tensor,
) -> tuple[dict, dict]:
    """Retain the mapping from the original selection to the inner split."""
    k = len(selected_y)
    fit, hold = inner.partition(k)
    if len(fit) < 4:
        policy = {arm: inner.Setting() for arm in inner.MODES}
        return policy, inner.record(k, fit, hold, policy, {}, [])
    table = Table(x.iloc[fit], selected_y[fit], x.iloc[hold])
    m, work = len(fit), {}
    with phase(work, "calibration"):
        source = basis[torch.as_tensor(np.r_[fit, hold], device=basis.device)]
        truth = torch.as_tensor(table.y, dtype=torch.float64, device=basis.device)
        rng = np.random.default_rng(2083)
        order = torch.as_tensor(rng.permutation(m), device=basis.device)
        scores, w = _combine(source, truth, order)
        risk = float((scores[:m]-truth).square().mean().sqrt())
        forecast = scores[m:].cpu().numpy()
        sigma = ((source[m:]-scores[m:, None]).square() @ w).sqrt().cpu().numpy()
        read = Evidence(scores, order, forecast, sigma, risk, {}, {})
        confidence = recipe.confidence(table.y, read)
    view, = list(views(table, np.arange(m), 1))
    ctx = engine.encode(view)
    values = {"off": ctx.statistics()}
    cost = stages(ctx.bill)
    work.update(prefix=cost["row"]+cost["col"], suffix=cost["icl"]+cost["decoder"])
    with phase(work, "write0"):
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
    for name, amount in zip(inner.STATES[1:], inner.DOSE, strict=True):
        values[name] = ctx.statistics(inner.query_dose(d, m, amount)[None])
    grid = np.array([[recipe.combine(mean, inner.odds(recipe.weight(width, read), s), read)
                      for s in inner.SHIFT] for mean, width in values.values()])
    # The first access to these targets is after every counterfactual is available.
    losses = inner.continuous_losses(grid, selected_y[hold], values["off"][1], risk)
    policy = inner.policies(*losses, k)
    return policy, inner.record(k, fit, hold, policy, work, losses)


def _cross(means: dict, widths: dict, read: Evidence, plans: dict) -> dict[str, np.ndarray]:
    native, old = means["off"], means["old"]
    original = recipe.weight(widths["off"], read)
    written = recipe.weight(widths["old"], read)
    values = {"only/off": native}
    for mode, plan in plans.items():
        a = inner.odds(original, plan.shift)
        b = inner.odds(written, plan.shift)
        w = recipe.weight(widths[mode], read)
        revised = inner.odds(w, plan.shift)
        p = means[mode]
        for arm, pred, weight in (("late", native, a), ("fixed", p, a), ("matched", native, revised),
                                  ("on", p, revised), ("fixed1", p, b), ("late1", native, b),
                                  ("output", old, a), ("output1", old, b),
                                  ("write", p, original), ("write1", p, w)):
            values[arm+"/"+mode] = recipe.combine(pred, weight, read)
        values["only/"+mode] = p
        values["shallow/"+mode] = read.refit
    for key in ("write", "output"):
        np.testing.assert_array_equal(values[key+"/old"], values["fixed/old"])
    for key in ("write1", "output1", "fixed1"):
        np.testing.assert_array_equal(values[key+"/old"], values["on/old"])
    return values


@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, basis, _ = recover(table, key, task, trial)
    k = len(ids)
    plans, receipt = estimate(engine, table.x.iloc[ids], table.y[ids], basis[:k])
    confidence = recipe.confidence(table.y[ids], read)
    states = {name: [] for name in ("off", *inner.MODES)}
    neural = 0
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        states["off"].append(ctx.statistics())
        neural += sum(ctx.bill.values())
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        delta = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
        for name in inner.MODES:
            dose = plans[name].dose
            if name != "old" and dose == 1.:
                states[name].append(states["old"][-1])
            else:
                states[name].append(ctx.statistics(inner.query_dose(delta, k, dose)[None]))
        del ctx
    if len({len(v) for v in states.values()}) != 1:
        raise ValueError("Missing views")
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    values = _cross(means, widths, read, plans)
    digest = reference(task, protocol, trial, key)
    if not np.array_equal(means["off"], digest.means["subset"]) or not np.array_equal(ids, digest.ids):
        raise ValueError("Changed support")
    truth = outcomes(task)
    scores = {k: score(y, truth) for k, y in values.items()}
    tag = "rf03" if protocol == "paper" else "rf04"
    verified = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
    for name, other in (("late/old", "late"), ("fixed/old", "off"), ("matched/old", "matched"), ("on/old", "on")):
        if scores[name] != verified["scores"][other+"/unit_floor128"]:
            raise ValueError(("Locked endpoint changed", name, task.name))
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                k=len(ids), q=len(truth), protocol=protocol, mode="inner", original=neural, receipt=receipt,
                views=len(states["off"]), ids=torch.from_numpy(ids.copy()), key=key)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.startswith("rinner") or not args.tag.isidentifier():
        raise ValueError(args.tag)
    torch.set_num_threads(3)
    engine = Frozen()
    errors = 0
    jobs = schedule(["internal"], tuple(args.trials))
    if args.pilot:
        jobs = [jobs[-1], jobs[0], jobs[60], jobs[9]]
    for task, trial in jobs:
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
