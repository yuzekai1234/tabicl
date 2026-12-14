"""Intervene on QASSMax length conditions for A800 regression.

    bash scripts/run_rars_unified.sh rlen1 4 4 1 study_rars_reg_evidence_length.py --tag rlen1
    bash scripts/run_rars_unified.sh rlen2 4 4 1 study_rars_reg_evidence_length.py --tag rlen2 --protocol paper
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_column_depth import encode
from _rars_evidence_length import MODES, plan, report_size, skill
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Context, Frozen, views
from _rars_reg_run import _claim, requested
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Match the original ordered supports and all transforms of the omitted rows
@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str) -> dict:
    table, key = inputs(task)
    ids, read, _, _ = recover(table, key, task, trial)
    confidence = recipe.confidence(table.y[ids], read)
    k, n = len(ids), len(table.y)
    outside = np.setdiff1d(np.arange(n), ids)
    states, costs = {}, []
    target = torch.as_tensor(table.y[ids], device=read.scores.device)
    explained = skill(target, read.scores[:k])
    sizes = [plan(name, n, k, explained) for name in MODES]
    count = requested(task, protocol)
    baseline = views(table, ids, count)
    extra = views(table, ids, count, probes=outside)
    for j, (src, other) in enumerate(zip(baseline, extra, strict=True)):
        if (not torch.equal(src.x, torch.cat((other.x[:k], other.x[n:])))
                or not torch.equal(src.y, other.y) or (src.mean, src.scale) != (other.mean, other.scale)):
            raise ValueError("Probe features changed native preprocessing")
        y = torch.as_tensor(table.y[outside], dtype=torch.float32, device=src.y.device)
        labels = torch.cat((src.y, (y-src.mean)/src.scale))
        field = recipe.continuous(src.mean, src.scale, read, confidence)
        original = None
        for entry in sizes:
            mode = entry.mode
            arm = "locked" if mode == "native" else mode
            if mode != "native" and entry.data == "native" and entry.column[0] == k:
                encoded = original
            else:
                with report_size(engine.model, entry, True):
                    encoded = encode(engine.model, engine.cfg, other.x, labels, k, entry.data, engine.precision)
            if mode == "native":
                original = encoded
            ctx = Context(engine, src, *encoded)
            d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            with report_size(engine.model, entry, False):
                for name, update in (("off", None), ("on", d[None])):
                    states.setdefault(name+"/"+arm, []).append(ctx.statistics(update))
            costs.append(dict(arm=arm, view=j, **encoded.bill))
            del ctx, encoded
    means = {k: np.mean([m for m, _ in z], axis=0) for k, z in states.items()}
    widths = {k: np.sqrt(np.mean([w**2 for _, w in z], axis=0)) for k, z in states.items()}
    weights = {k: recipe.weight(w, read) for k, w in widths.items()}
    values = {"only_"+k: m for k, m in means.items()}
    for arm in ("locked", *MODES[1:]):
        for source, prefix in (("off", ("late", "off")), ("on", ("matched", "on"))):
            for label, state in zip(prefix, ("off", "on"), strict=True):
                mean = means[state+"/"+arm]
                values[label+"/"+arm] = recipe.combine(mean, weights[source+"/"+arm], read)
                values["base_"+label+"/"+arm] = recipe.combine(mean, weights[source+"/locked"], read)
    digest = reference(task, protocol, trial, key)
    if not np.array_equal(means["off/locked"], digest.means["subset"]) or not np.array_equal(ids, digest.ids):
        raise ValueError("Changed support")
    truth = outcomes(task)
    scores = {k: score(y, truth) for k, y in values.items()}
    tag = "rf03" if protocol == "paper" else "rf04"
    verified = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
    for name in ("late", "off", "matched", "on"):
        if scores[name+"/locked"] != verified["scores"][name+"/unit_floor128"]:
            raise ValueError(("Locked endpoint changed", name, task.name))
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=n, k=k, q=len(truth), costs=costs,
                protocol=protocol, mode="evidence_length", key=key, ids=torch.from_numpy(ids.copy()),
                settings=[e.counts() for e in sizes])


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
