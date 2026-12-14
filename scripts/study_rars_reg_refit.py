"""Run the training-population comparison defined in docs/rars_reg_refit_protocol.md.

    bash scripts/run_rars_unified.sh rprf1 4 4 1 study_rars_reg_refit.py --tag rprf1
    python scripts/report_rars_reg_refit.py --tag rprf1

Requires the original deep endpoints, bank, block reads and refit cache.
The outcome loader is only used after all predictions have been constructed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_calibration import _moment, _solve
from _rars_reg_reader import Evidence, _weights
from _selective_shallow_flops import ReaderMeter
from study_rars_paired_refit import paired
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, stages, views
from _rars_reg_run import _claim, fingerprint, requested
from study_rars_block_reads import continuous
from study_rars_refit_cache import FOLDER, refit
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference
from study_rars_value import phase
from study_rars_reg_calibration import _cross

FILES = ("study_rars_reg_refit.py", "study_rars_paired_refit.py", "_rars_rei_recipe.py", "_rars_unified.py",
         "study_rars_reg_calibration.py", "_rars_reg_calibration.py")
CANDIDATES = ("full", "equal", "frozen")
EXTRA = ("solo", "small", "paired")
BASE = ("old", *CANDIDATES, *EXTRA)
MODES = BASE+tuple("read_"+m for m in BASE[1:])
MAIN = CANDIDATES+tuple("read_"+m for m in CANDIDATES)


# ---- A query's unique evidence computation. Neither support score nor risk may change.
def estimate(
    a: torch.Tensor,
    y: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    u: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, float]:
    """Use the selection-only, reduced, enlarged or midpoint validation panel."""
    if (mode not in BASE or a.size(1) != b.size(1) or b.shape != c.shape
            or len(a) != len(y) or len(c) != len(u)):
        raise ValueError("Unknown method or invalid measurements")
    if mode == "old":
        return _weights(a, y), 0.
    scale = y.std(correction=0)
    first = _moment(a, y, scale).value
    out = b if mode == "small" else .5*(b+c) if mode == "paired" else c
    second = _moment(out, u, scale).value
    alpha = 1. if mode == "solo" else .5 if mode == "equal" else len(u)/(len(a)+len(u))
    matrix = first.lerp(second, alpha)
    if mode != "frozen":
        return _solve(matrix, len(a)), alpha
    loss = first.diagonal()
    use = torch.where(loss <= 2.*loss.min()+1.e-12)[0]
    weights = loss.new_zeros(len(loss))
    weights[use] = _solve(matrix[use][:, use], len(a))
    return weights, alpha


def calibrated(
    read: Evidence,
    basis: torch.Tensor,
    refit: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    y: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    arm: str,
) -> tuple[Evidence, torch.Tensor, dict]:
    """The original support calibration, with one additional query contrast."""
    meter = ReaderMeter()
    k = len(y)
    if not (len(refit) == len(basis)-k and k == len(read.order) and weights.shape == (3, basis.size(1))):
        raise ValueError("Misaligned input")
    mode = arm.removeprefix("read_")
    side = arm != mode
    scores = torch.empty_like(read.scores)
    coeff, folds = [], []
    with meter.phase("calibrate"):
        a, d = read.order.tensor_split(2)
        for target, source in ((a, d), (d, a)):
            cw = _weights(basis[source], y[source])
            scores[target] = basis[target] @ cw
            coeff.append(cw)
            folds.append(dict(share=0., active=int((cw > 0.).sum())))
        risk = float((scores[:k]-y).square().mean().sqrt())
        v, alpha = estimate(basis[:k], y, b, c, u, mode)
        coeff.append(v)
        folds.append(dict(share=alpha, active=int((v > 0.).sum())))
        scores[k:] = basis[k:] @ (_weights(basis[:k], y) if side else v)
    with meter.phase("output"):
        forecast = refit @ v
        spread = ((refit-forecast[:, None]).square() @ v).sqrt()
    coeff = torch.stack(coeff)
    if not (torch.equal(scores[:k], read.scores[:k]) and torch.equal(coeff[:2], weights[:2])
            and risk == read.risk and torch.isfinite(scores).all() and abs(v.sum()-1.) < 1.e-10 and v.min() >= 0.):
        raise ValueError("Changed support or invalid coefficients")
    if (side or mode == "old") and not torch.equal(scores, read.scores):
        raise ValueError("Changed a fixed input")
    result = replace(read, scores=scores, weights=dict(zip(read.weights, v.tolist())), refit=forecast.cpu().numpy(),
                     disagreement=spread.cpu().numpy(), prior_disagreement=None)
    if mode == "old" and not (torch.equal(coeff, weights) and np.array_equal(result.refit, read.refit)
                              and np.array_equal(result.disagreement, read.disagreement)):
        raise ValueError("Changed output")
    return result, coeff, dict(folds=folds, work=meter.report()["total"])


# ---- Identical ordered inputs and one cold deployment ledger for each estimator
@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, basis, coeff = recover(table, key, task, trial)
    blocks = continuous(task, trial, key, ids, len(basis), len(table.y))
    if blocks["names"] != list(read.weights) or task.suite not in ("dev", "tune"):
        raise ValueError("Wrong source order or population")
    full = refit(task, trial, key, ids, read, coeff[-1])
    original = torch.load(result_path(FOLDER, task, trial), weights_only=True, map_location="cpu")
    u_ids = np.setdiff1d(np.arange(len(table.y)), ids)
    y, u = [torch.as_tensor(table.y[ix], device=basis.device, dtype=torch.float64) for ix in (ids, u_ids)]
    outside = blocks["calibration"].to(basis.device)
    revised = paired(task, trial, key, trial, torch.from_numpy(ids), len(table.y), blocks)
    if revised["names"] != list(read.weights):
        raise ValueError("Shifted coordinate order")
    expanded = revised["values"][0].to(basis.device)
    reads, notes, states, confidence = {}, {}, {"off": []}, {}
    for mode in MODES:
        new, w, info = calibrated(read, basis, full, outside, expanded, y, u, coeff, mode)
        reads[mode], states[mode] = new, []
        confidence[mode] = recipe.confidence(table.y[ids], new)
        notes[mode] = dict(info, risk=new.risk, confidence=confidence[mode], coeff=w.cpu(),
                           change=float((w[-1]-coeff[-1]).abs().sum()), injection=[])
    neural = 0
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        states["off"].append(ctx.statistics())
        neural += sum(stages(ctx.bill).values())
        meter = {}
        anchor = None
        for mode in BASE:
            with phase(meter, mode):
                field = recipe.continuous(view.mean, view.scale, reads[mode], confidence[mode])
                d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            if mode == "old":
                anchor = d[:len(ids)].clone()
            if not torch.equal(anchor, d[:len(ids)]):
                raise ValueError("Changed a support displacement")
            notes[mode]["injection"].append(meter[mode])
            states[mode].append(ctx.statistics(d[None]))
        del ctx
    for mode in MODES[len(BASE):]:
        key_mode = mode.removeprefix("read_")
        if not (np.array_equal(reads[key_mode].refit, reads[mode].refit)
                and np.array_equal(reads[key_mode].disagreement, reads[mode].disagreement)):
            raise ValueError("Two readouts for one method")
        notes[mode]["injection"] = notes["old"]["injection"]
        states[mode] = states["old"]
    if len({len(v) for v in states.values()}) != 1:
        raise ValueError("Missing views")
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    digest = reference(task, protocol, trial, key)
    if not np.array_equal(means["off"], digest.means["subset"]) or not np.array_equal(ids, digest.ids):
        raise ValueError("Changed ordered context")
    values = _cross(means, widths, reads, notes)
    for name in BASE[1:]:
        for out, src in (("fixed", "output"), ("late", "late"), ("shallow", "shallow")):
            np.testing.assert_array_equal(values[out+"/read_"+name], values[src+"/"+name])
    truth = outcomes(task)
    scores = {k: score(value, truth) for k, value in values.items()}
    tag = "rf03" if protocol == "paper" else "rf04"
    verified = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
    for name, other in (("late", "late"), ("fixed", "off"), ("matched", "matched"), ("on", "on")):
        if scores[name+"/old"] != verified["scores"][other+"/unit_floor128"]:
            raise ValueError(("Locked endpoint changed", name, task.name))
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y), k=len(ids),
                q=len(truth), protocol=protocol, notes=notes, code=fingerprint(FILES), key=key, views=len(states["off"]),
                original=read.costs, refit=original["work"], blocks=revised["costs"], neural=neural,
                small=blocks["costs"], subsets=revised["subsets"])


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.isidentifier() or not args.tag.startswith("rprf"):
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
