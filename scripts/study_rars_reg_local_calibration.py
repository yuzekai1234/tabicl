"""Apply the score correction on the original development-only regression measurements.

    bash scripts/run_rars_unified.sh rlocal1 4 4 1 study_rars_reg_local_calibration.py --tag rlocal1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, views
from torch import Tensor
from _rars_reg_run import _claim, requested
from _rars_local_calibration import MODES, continuous
from _rars_reg_reader import Evidence
from study_rars_refit_cache import refit
from study_rars_value import phase
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Weights were learned from the opposite support block or all supports
def corrections(
    read: Evidence, scores: Tensor, refitted: Tensor, weights: Tensor, y: Tensor,
) -> tuple[dict[str, Evidence], dict]:
    """Preserve both risk and disagreement to avoid confounding with output mixing."""
    k, q = len(y), len(refitted)
    pieces = {name: torch.empty_like(read.scores) for name in MODES[1:]}
    output, notes = {"old": read}, {}
    first, second = read.order.tensor_split(2)
    blocks = ((second, first), (first, second), (slice(k), slice(k, None)))
    for j, (fit, recv) in enumerate(blocks):
        bills, records = {}, {}
        w = weights[j]
        if not torch.equal(read.scores[recv], scores[recv] @ w):
            raise ValueError("Stale calibration")
        batch = scores[recv] if j < 2 else torch.cat((scores[recv], refitted))
        for mode in MODES[1:]:
            with phase(bills, mode):
                delta, note = continuous(scores[fit], y[fit], w, batch, mode)
            pieces[mode][recv] = read.scores[recv] + (delta if j < 2 else delta[:q])
            if j == 2:
                output[mode] = replace(read, scores=pieces[mode], refit=read.refit+delta[q:].cpu().numpy())
            records[mode] = note
        notes[j] = dict(bills=bills, records=records)
    return output, notes


def _cross(means: dict, widths: dict, reads: dict) -> dict[str, np.ndarray]:
    base = reads["old"]
    off, old = means["off"], means["old"]
    w0, w1 = [recipe.weight(widths[d], base) for d in ("off", "old")]
    values = {"only/off": off}
    for mode, read in reads.items():
        if not np.array_equal(w0, recipe.weight(widths["off"], read)):
            raise ValueError("Recalibration changed the weight for the fixed donor")
        p = means[mode]
        adaptive = recipe.weight(widths[mode], read)
        for arm, pred, weight in (("late", off, w0), ("fixed", p, w0), ("matched", off, adaptive),
                                  ("on", p, adaptive), ("fixed1", p, w1), ("late1", off, w1),
                                  ("output", old, w0), ("output1", old, w1)):
            values[arm+"/"+mode] = recipe.combine(pred, weight, read)
        values["only/"+mode] = p
        values["write/"+mode] = recipe.combine(p, w0, base)
        values["write1/"+mode] = recipe.combine(p, adaptive, base)
        values["shallow/"+mode] = read.refit
    for key in ("write", "output"):
        np.testing.assert_array_equal(values[key+"/old"], values["fixed/old"])
    for key in ("write1", "output1", "fixed1"):
        np.testing.assert_array_equal(values[key+"/old"], values["on/old"])
    return values


@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, basis, coeff = recover(table, key, task, trial)
    full = refit(task, trial, key, ids, read, coeff[-1])
    y = torch.as_tensor(table.y[ids], dtype=torch.float64, device=basis.device)
    reads, notes = corrections(read, basis, full, coeff, y)
    confidence = recipe.confidence(table.y[ids], read)
    states = {"off": []}
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        states["off"].append(ctx.statistics())
        for mode in MODES:
            field = recipe.continuous(view.mean, view.scale, reads[mode], confidence)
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
                k=len(ids), q=len(truth), protocol=protocol, mode="local", notes=notes, views=len(states["off"]),
                ids=torch.from_numpy(ids.copy()), key=key)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.startswith("rlocal") or not args.tag.isidentifier():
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
