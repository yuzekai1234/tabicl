"""Run the training-population comparison defined in docs/rars_reg_calibration_protocol.md.

    bash scripts/run_rars_unified.sh rpop1 4 4 1 study_rars_reg_calibration.py --tag rpop1
    python scripts/report_rars_reg_calibration.py --tag rpop1

Requires the original deep endpoints, bank, block reads and refit cache.
The outcome loader is only used after all predictions have been constructed.
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_calibration import MODES, calibrated
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, stages, views
from _rars_reg_run import _claim, fingerprint, requested
from study_rars_block_reads import continuous
from study_rars_refit_cache import FOLDER, refit
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference
from study_rars_value import phase


FILES = ("study_rars_reg_calibration.py", "_rars_reg_calibration.py", "_rars_rei_recipe.py", "_rars_unified.py")


# ---- Separate changes to the input and the final readout
def _cross(means: dict, widths: dict, reads: dict, notes: dict) -> dict:
    base = reads["old"]
    off, old = means["off"], means["old"]
    wbase = recipe.weight(widths["off"], base)
    values = {"only/off": off}
    for mode, read in reads.items():
        p = means[mode]
        w0 = recipe.weight(widths["off"], read)
        w1 = recipe.weight(widths[mode], read)
        notes[mode].update(weight_off=float(w0.mean()), weight_on=float(w1.mean()),
                           differ=float(np.abs(w0-wbase).mean()))
        for arm, pred, weight in (("late", off, w0), ("fixed", p, w0), ("matched", off, w1), ("on", p, w1)):
            values[arm+"/"+mode] = recipe.combine(pred, weight, read)
        values["only/"+mode] = p
        values["write/"+mode] = recipe.combine(p, wbase, base)
        values["output/"+mode] = recipe.combine(old, w0, read)
        values["forecast/"+mode] = recipe.combine(old, wbase, read)
        values["weight/"+mode] = recipe.combine(old, w0, base)
        values["shallow/"+mode] = read.refit
    for key in ("write", "output", "forecast", "weight"):
        np.testing.assert_array_equal(values[key+"/old"], values["fixed/old"])
    return values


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
    reads, notes, states, confidence = {}, {}, {"off": []}, {}
    for mode in MODES:
        new, w, info = calibrated(read, basis, full, outside, y, u, coeff, mode)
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
        for mode in MODES:
            with phase(meter, mode):
                field = recipe.continuous(view.mean, view.scale, reads[mode], confidence[mode])
                d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            notes[mode]["injection"].append(meter[mode])
            states[mode].append(ctx.statistics(d[None]))
        del ctx
    if len({len(v) for v in states.values()}) != 1:
        raise ValueError("Missing views")
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    digest = reference(task, protocol, trial, key)
    if not np.array_equal(means["off"], digest.means["subset"]) or not np.array_equal(ids, digest.ids):
        raise ValueError("Changed ordered context")
    values = _cross(means, widths, reads, notes)
    truth = outcomes(task)
    scores = {k: score(value, truth) for k, value in values.items()}
    tag = "rf03" if protocol == "paper" else "rf04"
    verified = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
    for name, other in (("late", "late"), ("fixed", "off"), ("matched", "matched"), ("on", "on")):
        if scores[name+"/old"] != verified["scores"][other+"/unit_floor128"]:
            raise ValueError(("Locked endpoint changed", name, task.name))
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y), k=len(ids),
                q=len(truth), protocol=protocol, notes=notes, code=fingerprint(FILES), key=key, views=len(states["off"]),
                original=read.costs, refit=original["work"], blocks=blocks["costs"], neural=neural)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.isidentifier() or not args.tag.startswith("rpop"):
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
