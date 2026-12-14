"""Disentangle group mass and within-group matching on the original development-only regression measurements.

    bash scripts/run_rars_unified.sh rgtra1 4 4 1 study_rars_reg_group_transport.py --tag rgtra1
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, _stats, views
from _rars_reg_run import _claim, requested
from _rars_group_transport import propagate, summarize
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection
from study_rars_reg_routes import reference


# ---- No held-out target is available to the model or to any donor
@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, _, _ = recover(table, key, task, trial)
    active, seed = selection(table, task, trial)
    if not np.array_equal(active, ids):
        raise ValueError("Changed row order")
    confidence = recipe.confidence(table.y[ids], read)
    model = engine.model.icl_predictor
    states, traces = {}, []
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)[None]
        k = ctx.k
        off = torch.cat((ctx.active, ctx.hidden[:, k:]), 1)
        on = (off.float()+d).to(off.dtype)
        with torch.autocast("cuda", enabled=engine.cfg.ICL_CONFIG.use_amp):
            arms, info = propagate(model, off, on, view.y, seed, False, lambda x: x[0, k:].float())
        traces.append((info, view.mean, view.scale))
        for name, q in arms.items():
            obs = view.restore(_stats(q)), q.std(dim=-1).double().cpu().numpy()*view.scale
            states.setdefault(name, []).append(obs)
        for name, delta in (("off", None), ("old", d)):
            for a, b in zip(states[name][-1], ctx.statistics(delta), strict=True):
                if not np.array_equal(a, b):
                    raise ValueError(("Native trajectory mismatch", name))
        del ctx, arms, off, on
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
    reports = [summarize(info, torch.as_tensor((truth-mean)/scale, device="cuda"), False)
               for info, mean, scale in traces]
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y), k=len(ids),
                q=len(truth), protocol=protocol, views=reports, key=key, ids=torch.from_numpy(ids.copy()),
                seed=seed)


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=("paper", "single"), default="single")
    args = p.parse_args()
    if not args.tag.startswith("rgtra") or not args.tag.isidentifier():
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
