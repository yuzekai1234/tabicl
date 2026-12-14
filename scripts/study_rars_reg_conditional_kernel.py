"""Apply the conditional kernel on the original development-only regression measurements.

    bash scripts/run_rars_unified.sh rcondk1 4 4 1 study_rars_reg_conditional_kernel.py --tag rcondk1
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, stages, views
from _rars_reg_run import _claim, requested
from _rars_conditional_kernel import MODES, displacements, kernel
from _rars_reg_sources import _design, _features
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
    return kernel(fit, y, recv, 0, seed, bill)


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
    ids, read, basis, _ = recover(table, key, task, trial)
    active, seed = selection(table, task, trial)
    if not np.array_equal(ids, active):
        raise ValueError("Order mismatch")
    notes = dict(neural=0, work={})
    other = np.setdiff1d(np.arange(len(table.y)), ids)
    extra = _read(table, other, ids, seed, basis.device, notes["work"])
    confidence = recipe.confidence(table.y[ids], read)
    states = {"off": []}
    reads = {key: read for key in MODES}
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        states["off"].append(ctx.statistics())
        notes["neural"] += sum(stages(ctx.bill).values())
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        delta = displacements(ctx.hidden[0], field, extra, recipe.REAL_LAMBDA, notes)
        for name, d in delta.items():
            states.setdefault(name, []).append(ctx.statistics(d[None]))
        del ctx, delta, d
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
                k=len(ids), q=len(truth), protocol=protocol, mode="condition", notes=notes, views=len(states["off"]),
                ids=torch.from_numpy(ids.copy()), key=key)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.startswith("rcondk") or not args.tag.isidentifier():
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
