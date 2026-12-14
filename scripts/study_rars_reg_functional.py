"""Probe the same frozen response directions on internal regression datasets.

    bash scripts/run_rars_unified.sh rjacff 4 4 1 study_rars_reg_functional.py --mode response --tag rjacff
    python scripts/report_rars_reg_rei.py --tag rjacff

In these internal tables "old" denotes the current, predeclared unified method.
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_cascade import propagate
from _rars_ffmap import candidates
from _rars_reg_data import SEEDS, Task, inputs, outcomes, score
from _rars_reg_model import Context, Frozen, _stats, views
from _rars_reg_run import _claim, requested
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- Match unmodified, positive and negative native trajectories exactly
def _routes(
    ctx: Context, pred: torch.nn.Module, d: torch.Tensor, mode: str,
    scores: torch.Tensor, order: torch.Tensor, record: list[torch.Tensor],
) -> dict:
    k = ctx.k
    off = torch.cat((ctx.active, ctx.hidden[:, k:]), 1)
    pos = (off.float() + d).to(off.dtype)
    neg = (off.float() - d).to(off.dtype)
    if mode in ("mirror", "midpoint"):
        from _rars_mirror_attention import continuous

        if mode == "mirror":
            from _rars_mirror_attention import run
        else:
            from _rars_midpoint_bias import run

        a, t = continuous(ctx.view.y, scores)
        out, trace = run(pred, off, pos, a, t, lambda x: x[0, k:].float())
        record.append(trace.cpu())
    elif mode == "transfer":
        from _rars_trace_gain import run

        out = run(pred, off, pos, ctx.hidden[0], d[0], order, lambda x: x[0, k:].float())
    elif mode in ("similarity", "boost", "readable", "bilinear"):
        from _rars_similarity import run

        out, trace = run(pred, off, pos, neg, scores, ctx.hidden[0], k, lambda x: x[0, k:].float(), mode, order)
        if trace is not None:
            record.append(trace.cpu())
    else:
        out = propagate(pred, off, pos, neg, k, lambda x: x[0, k:].float(), mode)
    result = {}
    for name, q in out.items():
        result[name] = ctx.view.restore(_stats(q)), q.std(dim=-1).double().cpu().numpy() * ctx.view.scale
    for name, delta in (("off", None), ("old", d), ("neg", -d)):
        if name in result and any(not np.array_equal(x, y)
                                  for x, y in zip(result[name], ctx.statistics(delta), strict=True)):
            raise ValueError(("Changed native trajectory", name))
    return result


# ---- The same weights from the unmodified, modified and individual forecasts
@torch.no_grad()
def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str, mode: str) -> dict:
    table, key = inputs(task)
    ids, read, basis, coeff = recover(table, key, task, trial)
    confidence = recipe.confidence(table.y[ids], read)
    model = engine.model.icl_predictor
    if mode == "covariance":
        from study_rars_covariance import get_real

        vote, variation = get_real(task, trial, key, ids, basis)
    if mode == "blocks":
        from study_rars_block_reads import continuous

        repeated = continuous(task, trial, key, ids, len(basis), len(table.y))
        if repeated["names"] != list(read.weights):
            raise ValueError("Different continuous coordinates")
    states, record = {}, []
    for view in views(table, ids, requested(task, protocol)):
        ctx = engine.encode(view)
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        if mode in (
            "cascade", "parity", "similarity", "boost", "readable", "bilinear", "transfer", "mirror", "midpoint",
        ):
            d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            for name, stats in _routes(ctx, model, d[None], mode, field.scores, field.order, record).items():
                states.setdefault(name, []).append(stats)
            del ctx
            continue
        states.setdefault("off", []).append(ctx.statistics())
        if mode == "covariance":
            from _rars_forest_covariance import candidates as covariance

            proposals = covariance(
                ctx.hidden[0], field, (vote-view.mean)/view.scale, variation/view.scale, recipe.REAL_LAMBDA, record,
            )
        elif mode == "blocks":
            from _rars_block_injection import candidates as block_updates, continuous as block_evidence

            measured = block_evidence(view.mean, view.scale, field, coeff, basis, repeated["values"][0])
            proposals = block_updates(ctx.hidden[0], field, measured, recipe.REAL_LAMBDA, record)
        elif mode == "foldmatch":
            from _rars_matched_folds import candidates as matched, continuous as fold_queries

            query = fold_queries(view.mean, view.scale, field, basis, coeff)
            proposals = matched(ctx.hidden[0], field, query, recipe.REAL_LAMBDA, record)
        elif mode == "condition":
            from _rars_condition import candidates as condition

            d = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
            proposals = condition(d, field.order, view.y.reshape(-1, 1), field.scores[:, :1], record)
        elif mode in ("partial", "alignment"):
            from _rars_partial_reads import continuous as references
            from _rars_partial_signal import candidates as partial_candidates

            target, refs = references(view.y, view.mean, view.scale, field, basis, coeff)
            if mode == "alignment":
                from _rars_alignment_gain import candidates as aligned

                proposals = aligned(ctx.hidden[0], field, target, refs, recipe.REAL_LAMBDA, record)
            else:
                proposals = partial_candidates(ctx.hidden[0], field, target, refs, recipe.REAL_LAMBDA)
        elif mode in ("secant", "source_metric"):
            if mode == "secant":
                from _rars_secant_field import continuous
            else:
                from _rars_source_metric import continuous

            predictions = (basis-view.mean)/view.scale
            proposals = continuous(ctx.hidden[0], field, predictions, coeff)
        else:
            proposals = candidates(model, ctx.hidden[0], field, recipe.REAL_LAMBDA, mode)
        for name, d in proposals:
            if not torch.isfinite(d).all():
                raise ValueError(("Invalid candidate", name))
            states.setdefault(name, []).append(ctx.statistics(d[None]))
        del ctx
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
                k=len(ids), q=len(truth), protocol=protocol, mode=mode,
                similarity=torch.stack(record) if record else None,
                diagnostics=dict(views=len(states["off"]), confidence=confidence, risk=read.risk))


def main() -> None:
    """No test suite option. Revisit each development task under the same seed mapping."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--mode", required=True)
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
                result = _evaluate(engine, task, trial, args.protocol, args.mode)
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
