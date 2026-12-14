"""Keep only the cached column summaries when measuring support without direct labels.

    bash scripts/run_rars_unified.sh rself1 4 4 1 study_rars_reg_unlabeled.py --tag rself1
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, views
from _rars_reg_run import _claim, requested
from _rars_unlabeled import candidates, paired_input
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Same base point, output and donor width. All extra read-backs are charged.
@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, _, _ = recover(table, key, task, trial)
    confidence = recipe.confidence(table.y[ids], read)
    states, records, costs = {}, [], []
    k = len(ids)
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        h, neutral, bill = paired_input(engine.model, engine.cfg, view.x, view.y, engine.precision)
        if not torch.equal(h, ctx.hidden):
            raise ValueError("Changed input")
        records.append(dict(input_shift=float((neutral.float()-h[0, :k]).norm()/h[0, :k].float().norm())))
        costs.append(bill)
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        states.setdefault("off", []).append(ctx.statistics())
        for name, delta in candidates(h[0], neutral, field, recipe.REAL_LAMBDA):
            if name == "old":
                baseline = delta
            if name == "paired":
                records[-1].update(support=float((delta[:k]-baseline[:k]).norm()),
                                   query=float((delta[k:]-baseline[k:]).norm()), norm=float(baseline.norm()))
            states.setdefault(name, []).append(ctx.statistics(delta[None]))
        del ctx, neutral, h
    if len({len(v) for v in states.values()}) != 1:
        raise ValueError("Missing views")
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    weights = {k: recipe.weight(w, read) for k, w in widths.items()}
    values = {"only/"+k: m for k, m in means.items()}
    for name, mean in means.items():
        for source in ("off", "old", "adaptive"):
            donor = name if source == "adaptive" else source
            values[source+"/"+name] = recipe.combine(mean, weights[donor], read)
    digest = reference(task, protocol, trial, key)
    if not np.array_equal(means["off"], digest.means["subset"]) or not np.array_equal(ids, digest.ids):
        raise ValueError("Changed support")
    truth = outcomes(task)
    scores = {k: score(y, truth) for k, y in values.items()}
    tag = "rf03" if protocol == "paper" else "rf04"
    verified = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
    for name, other in (("off/off", "late"), ("off/old", "off"), ("old/off", "matched"), ("old/old", "on")):
        if scores[name] != verified["scores"][other+"/unit_floor128"]:
            raise ValueError(("Locked endpoint changed", name, task.name))
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                k=k, q=len(truth), protocol=protocol, mode="unlabeled", records=records, costs=costs,
                ids=torch.from_numpy(ids.copy()), key=key)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.isidentifier():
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
