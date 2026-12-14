"""Apply the localized kernel on the original development-only regression measurements.

    bash scripts/run_rars_unified.sh rnear1 4 4 1 study_rars_reg_neighborhood.py --tag rnear1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, stages, views
from torch import Tensor
from _rars_reg_run import _claim, requested
from _rars_neighborhood import MODES, extend, extract
from _rars_reg_reader import Evidence, _combine
from _rars_reg_sources import _design, _features
from study_rars_refit_cache import refit
from study_rars_value import phase
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection
from study_rars_reg_routes import reference


# ---- Use identical training-only features and standardization to the original reader.
def _read(table: Table, train: np.ndarray, ids: np.ndarray, seed: int, device: torch.device, bill: dict) -> dict:
    x, q, ncat = _features(table, train, ids)
    mean, std = table.y[train].mean(), table.y[train].std() or 1.
    normalized = ((table.y[train]-mean)/std).astype(np.float32)
    with phase(bill, "design"):
        a, b, y = (torch.tensor(v, device=device) for v in (x, q, normalized))
        fit, recv = _design(a, b, ncat)
    readings = extract(fit, y, recv, 0, seed, bill)
    return {k: z*std+mean for k, z in readings.items()}


def corrections(
    table: Table, ids: np.ndarray, seed: int, read: Evidence, basis: Tensor, full: Tensor, y: Tensor,
) -> tuple[dict[str, Evidence], dict]:
    """Recalibrate each group, including the implicit uncertainty of the new measurement."""
    work = [{}, {}]
    all_rows = np.arange(len(table.y))
    local = _read(table, np.setdiff1d(all_rows, ids), ids, seed, basis.device, work[0])
    refit_local = _read(table, all_rows, ids[:0], seed, basis.device, work[1])
    pos = list(read.weights).index("gaussian3")
    reads, calibration, weights = {}, {}, {}
    for mode in MODES:
        with phase(calibration, mode):
            inputs = extend(basis, local, mode, pos, 1)
            complete = extend(full, refit_local, mode, pos, 1)
            scores, w = _combine(inputs, y, read.order)
            risk = (scores[:len(ids)]-y).square().mean().sqrt()
            pred = complete @ w
            spread = ((complete-pred[:, None]).square() @ w).sqrt()
        names = list(read.weights)
        if mode == "replace":
            names[pos] = "near"
        elif mode != "old":
            names.append("near")
        weights[mode] = float(w[pos if mode in ("old", "replace") else -1])
        if mode == "old":
            if not torch.equal(scores, read.scores) or not np.array_equal(pred.cpu().numpy(), read.refit):
                raise ValueError("Changed base")
            reads[mode] = read
        else:
            reads[mode] = replace(read, scores=scores, risk=float(risk), refit=pred.cpu().numpy(),
                                  disagreement=spread.cpu().numpy(), weights=dict(zip(names, w.tolist(), strict=True)),
                                  prior_disagreement=None)
    return reads, dict(work=work, calibration=calibration, weights=weights)


def _cross(means: dict, widths: dict, reads: dict) -> dict[str, np.ndarray]:
    base = reads["old"]
    off, old = means["off"], means["old"]
    wbase = recipe.weight(widths["off"], base)
    values = {"only/off": off}
    for mode, read in reads.items():
        p = means[mode]
        w0, w1 = (recipe.weight(widths[s], read) for s in ("off", mode))
        prev = recipe.weight(widths["old"], read)
        for arm, pred, weight in (("late", off, w0), ("fixed", p, w0), ("matched", off, w1), ("on", p, w1),
                                  ("output", old, w0), ("output1", old, prev), ("late1", off, prev)):
            values[arm+"/"+mode] = recipe.combine(pred, weight, read)
        values["only/"+mode] = p
        values["write/"+mode] = recipe.combine(p, wbase, base)
        values["write1/"+mode] = recipe.combine(p, recipe.weight(widths[mode], base), base)
        values["shallow/"+mode] = read.refit
    for key in ("write", "output"):
        np.testing.assert_array_equal(values[key+"/old"], values["fixed/old"])
    for key in ("write1", "output1"):
        np.testing.assert_array_equal(values[key+"/old"], values["on/old"])
    return values


@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, basis, coeff = recover(table, key, task, trial)
    full = refit(task, trial, key, ids, read, coeff[-1])
    y = torch.as_tensor(table.y[ids], dtype=torch.float64, device=basis.device)
    active, seed = selection(table, task, trial)
    if not np.array_equal(ids, active):
        raise ValueError("Order mismatch")
    reads, notes = corrections(table, ids, seed, read, basis, full, y)
    confidence = {m: recipe.confidence(table.y[ids], v) for m, v in reads.items()}
    notes["neural"] = 0
    states = {"off": []}
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        states["off"].append(ctx.statistics())
        notes["neural"] += sum(stages(ctx.bill).values())
        for mode in MODES:
            field = recipe.continuous(view.mean, view.scale, reads[mode], confidence[mode])
            delta = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            states.setdefault(mode, []).append(ctx.statistics(delta[None]))
        del ctx
    if len({len(v) for v in states.values()}) != 1:
        raise ValueError("Missing views")
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    values = _cross(means, widths, reads)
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
                k=len(ids), q=len(truth), protocol=protocol, mode="near", notes=notes, views=len(states["off"]),
                ids=torch.from_numpy(ids.copy()), key=key)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.startswith("rnear") or not args.tag.isidentifier():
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
