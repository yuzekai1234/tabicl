"""Blind regression sweep using exactly the archived folds and refit.

    bash scripts/run_rars_unified.sh rgri 0 8 1 study_rars_reg_rei.py --tag rs1 --mode sweep

Standalone scoring: python scripts/report_rars_reg_rei.py --tag rs1
The tag and mode identify separate exploratory experiments, not a test-time
model choice. No official evaluation is implemented here.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import time
import traceback

import numpy as np
import torch
from torch import Tensor

from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_model import Context, Frozen, views
from _rars_reg_reader import Evidence, fuse, innovation
from _rars_reg_run import _claim, requested
from _rars_rei import continuous, fixed, sweep
from _rars_geometry import fields
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import gain, reference


def messages(
    ctx: Context, z: Tensor, read: Evidence, base: Tensor, weights: Tensor, amp: float, mode: str,
) -> Iterator[tuple[str, Tensor]]:
    """Produce alternative fields without touching evidence, order, fusion or decoder."""
    if mode == "transfer":
        from _rars_transfer_rei import transfer
        yield from transfer(ctx.hidden[0], continuous(z, read.order, amp))
    elif mode == "multi":
        from _rars_links import real_link
        from _rars_transfer_rei import transfer
        for arm, d in transfer(ctx.hidden[0], continuous(z, read.order, amp)):
            if arm in ("delta2", "delta8", "delta32", "gate8", "alone", "reversed"):
                yield arm, d
        for arm, d in real_link(ctx.hidden[0], z, read.order, amp, read.risk / ctx.view.scale):
            if arm in ("kernel", "kernel_delta", "kernel_limited"):
                yield arm, d
    elif mode == "leverage":
        from _rars_leverage import leverage
        yield from leverage(ctx.hidden[0], continuous(z, read.order, amp))
    elif mode == "screen":
        from _rars_unified import scalar_field
        from _rars_injection_dev import screen
        yield from screen(ctx.hidden[0], scalar_field(z, read.order, 2. * amp))
    elif mode == "kernel":
        from _rars_kernel_rei import proposals
        yield from proposals(ctx.hidden[0], z, read.order, amp, read.risk / ctx.view.scale)
    elif mode == "multi_kernel":
        from _rars_kernel_rei import real_field
        from _rars_unified import scalar_field, inject
        for lam in (4, 8):
            yield f"linear{lam}", inject(ctx.hidden[0], scalar_field(z, read.order, 2. * amp), lam=lam)
            for name, strength, bandwidth in (("half", .5, 1.), ("wide", 1., 2.), ("direct", 1., 1.)):
                f = real_field(z, read.order, 2. * amp, strength, bandwidth)
                yield name+str(lam), inject(ctx.hidden[0], f, lam=lam)
    elif mode == "information":
        from _rars_information import scalar
        yield from scalar(ctx, z, read, amp)
    elif mode == "reliability":
        from _rars_reliability import shrink
        yield from shrink(ctx.hidden[0], z, read.order, amp, read.risk / ctx.view.scale)
    elif mode == "folded":
        from _rars_kernel_rei import real_field
        from _rars_folded import folded
        yield from folded(ctx.hidden[0], real_field(z, read.order, 2. * amp, .5), 8.)
    elif mode == "distribution":
        from _rars_distribution import distributions
        yield from distributions(ctx.hidden[0], z, read.order, base, weights, amp)
    elif mode == "deflate":
        from _rars_kernel_rei import real_field
        from _rars_deflate import deflate
        yield from deflate(ctx.hidden[0], real_field(z, read.order, 2. * amp, .5))
    elif mode == "multi_deflate":
        from _rars_kernel_rei import real_field
        from _rars_deflate import deflate
        for key, d in deflate(ctx.hidden[0], real_field(z, read.order, 2. * amp, .5)):
            if key in {"base4", "base8", "residual4", "mid4", "mid8", "pure4"}:
                yield key, d
    elif mode == "link":
        from _rars_links import real_link
        yield from real_link(ctx.hidden[0], z, read.order, amp, read.risk / ctx.view.scale)
    elif mode == "geometry":
        d = amp * innovation(ctx.hidden, z, read.order)[0][0]
        yield from fields(ctx.hidden[0], d, read.order)
    elif mode == "sweep":
        for name, args in (("", ()), ("parts_", (base, weights))):
            field = continuous(z, read.order, amp, *args)
            for arm, step in sweep(ctx.hidden[0], field):
                yield name + arm, step
    else:
        raise ValueError(mode)


def _norm(d: Tensor, h: Tensor) -> float:
    return float(d.norm() / h.norm().clamp_min(1.e-9))


def _one(
    ctx: Context, read: Evidence, basis: Tensor, weights: Tensor, amp: float, mode: str,
) -> tuple[dict, dict]:
    base = (basis - ctx.view.mean) / ctx.view.scale
    z = read.coordinates(ctx.view.mean, ctx.view.scale)
    old = amp * innovation(ctx.hidden, z, read.order)[0]
    answers = {"off": ctx.statistics(), "old": ctx.statistics(old)}
    k, h = ctx.k, ctx.hidden[0]
    stats = dict(z_sd=float(z[:k].std(correction=0)), z_mean=float(z[:k].mean()),
                 rms_old=_norm(old[0, :k], h[:k]), query_old=_norm(old[0, k:], h[k:]))
    for key, delta in messages(ctx, z, read, base, weights, amp, mode):
        assert key not in answers
        answers[key] = ctx.statistics(delta[None])
        stats["rms_" + key] = _norm(delta[:k], h[:k])
        stats["query_" + key] = _norm(delta[k:], h[k:])
    return answers, stats


@torch.no_grad()
def predict(
    engine: Frozen, table: Table, ids: np.ndarray, read: Evidence, basis: Tensor, weights: Tensor,
    count: int, mode: str,
) -> tuple[dict, dict]:
    """One matched counterfactual per view, plus two common-weight sensitivity analyses."""
    amp = gain(table, ids, read)
    answers, details = {}, []
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        pred, diagnostics = _one(ctx, read, basis, weights, amp, mode)
        details.append(diagnostics)
        for key, row in pred.items():
            answers.setdefault(key, []).append(row)
        del ctx
    statistics = {key: float(np.mean([row[key] for row in details])) for key in details[0]}
    means = {key: np.mean([x for x, _ in rows], axis=0) for key, rows in answers.items()}
    widths = {key: np.sqrt(np.mean([s**2 for _, s in rows], axis=0)) for key, rows in answers.items()}
    results = {"only/" + key: val for key, val in means.items()}
    for donor in ("off", "old"):
        _, weight = fuse(means[donor], widths[donor], read)
        for name, value in means.items():
            results[donor + "/" + name] = value + weight * (read.refit - value)
    for name, value in means.items():
        results["adaptive/" + name] = fuse(value, widths[name], read)[0]
    statistics.update(gain=amp, risk=read.risk, views=len(details))
    return results, statistics


def _evaluate(engine: Frozen, task: Task, trial: int, protocol: str, mode: str) -> dict:
    table, digest = inputs(task)
    ids, read, basis, weights = recover(table, digest, task, trial)
    values, diagnostics = predict(engine, table, ids, read, basis, weights, requested(task, protocol), mode)
    old = reference(task, protocol, trial, digest)
    assert np.array_equal(ids, old.ids)
    for key, saved in (("only/off", "subset"), ("only/old", "write_only"), ("off/off", "late_only"),
                       ("old/old", "ours"), ("old/off", "matched")):
        assert np.array_equal(values[key], old.means[saved]), (key, saved, task.name)
    truth = outcomes(task)
    scores = {name: score(p, truth) for name, p in values.items()}
    return dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                k=len(ids), q=len(truth), protocol=protocol, mode=mode, diagnostics=diagnostics)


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
