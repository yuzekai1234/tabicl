"""Run matched input column baselines for frozen regression without evaluation targets.

    bash scripts/run_rars_unified.sh rin01 4 4 1 study_rars_reg_union_inputs.py --protocols single
    bash scripts/run_rars_unified.sh rin02 4 4 1 study_rars_reg_union_inputs.py --protocols paper

The input, widths, original pass and deployed pass are regenerated before
any archived prediction is opened. Extra columns are appended after each
original transform, retaining its exact order, view count and real labels.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_append_inputs import COMMON, ZEROS, features, matched
from _rars_reg_data import CHECKSUM, SEEDS, Task, file_hash, inputs, seed_for
from _rars_reg_model import Frozen, View, stages, views
from _rars_reg_run import (
    PROTOCOLS, Prediction, _claim, destination, fingerprint, read_result, requested, versions, write_result,
)
from predict_rars_continuous import _endpoint, digest
from study_rars_reg_bank import ROOT, SOURCE, recover, schedule
from study_rars_reg_union import FILES as MAIN_FILES, FOLDER as MAIN


# ---- Actual neural prefixes are distinct for different column widths
FOLDER = ROOT / "reg_union_inputs"
FILES = MAIN_FILES + ("_rars_append_inputs.py", "study_rars_reg_union_inputs.py")
ARMS = tuple(tag+suffix for tag in COMMON for suffix in ("", "_only", "_fixed"))


@torch.no_grad()
def evaluate(
    engine: Frozen, task: Task, trial: int, proto: str, identity: str, env: dict, primary: Path, path: Path,
) -> None:
    """Verify both natural controls and their weights with the original sealed artifact."""
    table, key = inputs(task)
    ids, read, _, _ = recover(table, key, task, trial)
    count = requested(task, proto)
    reliability = recipe.confidence(table.y[ids], read)
    original = digest(ids, read.order, read.scores, read.refit, read.disagreement)
    rows = {t: [] for t in ("subset", "write", *COMMON)}
    counts = {t: Counter() for t in ("subset", *COMMON)}
    widths, trace = [], []
    attrs = scope = None
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        widths.append(view.x.size(1))
        counts["subset"].update(stages(ctx.bill))
        before = digest(view.x, view.y, ctx.active, ctx.hidden)
        rows["subset"].append(ctx.statistics())
        field = recipe.continuous(view.mean, view.scale, read, reliability)
        delta = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)[None]
        rows["write"].append(ctx.statistics(delta))
        trace.append([before, digest(delta)])
        if before != digest(view.x, view.y, ctx.active, ctx.hidden):
            raise ValueError("Changed row or native prefix")
        del ctx, delta
        if attrs is None:
            scope = digest(field.scores, field.order)
            attrs = features(field, group=engine.spec.group_size)
        elif digest(field.scores, field.order) != scope:
            raise ValueError("Expected a common target transform")
        for tag, values in attrs.items():
            if values.ndim == 2:
                alt = View(torch.cat((view.x, values), dim=1), view.y, view.mean, view.scale)
                changed = engine.encode(alt)
            else:
                changed = engine.encode(view, values[None])
            rows[tag].append(changed.statistics())
            counts[tag].update(stages(changed.bill))
            del changed
    matched(counts)
    if original != digest(ids, read.order, read.scores, read.refit, read.disagreement):
        raise ValueError("Evidence changed")
    endpoints = {t: _endpoint(v) for t, v in rows.items()}
    raw, sd = endpoints["subset"]
    joined, sd1 = endpoints["write"]
    a, b = recipe.weight(sd, read), recipe.weight(sd1, read)
    checks = dict(subset=raw, write=joined, late=recipe.combine(raw, a, read), fixed=recipe.combine(joined, a, read),
                  matched=recipe.combine(raw, b, read), proposed=recipe.combine(joined, b, read), reader=read.refit)

    # A fixed donor requires a separate unaugmented prefix, not only one additional ICL execution.
    means, bills, details = {}, {}, {}
    partial = read.costs["omitted"]["matmul"] + read.costs["calibration"]["matmul"]
    total = partial + read.costs["refit"]["matmul"]
    donor = sum(counts["subset"].values())
    for tag in COMMON:
        mu, spread = endpoints[tag]
        w = recipe.weight(spread, read)
        details[tag] = dict(width=digest(spread), weight=digest(w), average=float(w.mean()))
        means[tag] = recipe.combine(mu, w, read)
        means[tag+"_only"] = mu
        means[tag+"_fixed"] = recipe.combine(mu, a, read)
        bills[tag] = dict(counts[tag], reader=total)
        bills[tag+"_only"] = dict(counts[tag], reader=0 if tag in ZEROS else partial)
        bills[tag+"_fixed"] = dict(counts[tag], reader=total, extra_forward=donor)
    if set(means) != set(ARMS):
        raise ValueError("Missing control")
    meta, ref = read_result(primary)
    rec = ref.diagnostics
    if (meta["data_sha"] != key or meta["checkpoint"] != CHECKSUM or meta["part"] != str(trial)
            or meta["protocol"] != proto or meta["task"]["name"] != task.name
            or meta["seed"] != seed_for(task.name, task.split, trial) or meta["bank_sha"] != SOURCE
            or not np.array_equal(ids, ref.ids) or widths != ref.features or len(ids) != (len(table.y)+3)//4
            or rec["trace"] != trace or rec["evidence"] != original or rec["alpha0"] != digest(a)
            or rec["alpha1"] != digest(b) or rec["sd_hash"] != digest(sd, sd1)
            or counts["subset"] != Counter(ref.bills["subset"]) or ref.bills["late"]["reader"] != total):
        raise ValueError("Natural endpoint metadata mismatch")
    if any(not np.array_equal(v, ref.means[key]) for key, v in checks.items()):
        raise ValueError("Natural prediction drift")
    notes = dict(evidence=original, field=scope, trace=trace, alpha0=digest(a), alpha1=digest(b),
                 controls={name: digest(v) for name, v in checks.items()}, channels=details, donor=donor,
                 added={tag: list(t.shape[1:]) for tag, t in attrs.items()})
    pred = Prediction(ids, means, bills, widths, notes)
    pred.validate(len(table.y), len(table.query), count)
    info = dict(n=len(table.y), q=len(table.query), d=table.x.shape[1], task=asdict(task), requested=count,
                data_sha=key, part=str(trial), protocol=proto, checkpoint=CHECKSUM, precision="fp32",
                code_sha=identity, bank_sha=SOURCE, seed=meta["seed"], versions=env, main_sha=file_hash(primary),
                scores_sha={k: digest(v) for k, v in means.items()})
    write_result(path, info, pred)


# ---- Reuse only complete, immutable source trials
def main() -> None:
    """Run in independent workers with a kernel lock per view protocol and trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--trials", nargs="+", choices=SEEDS, default=SEEDS, type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    identity, env = fingerprint(FILES), versions()
    engine = Frozen()
    tasks = schedule(["formal"], tuple(args.trials))[args.start:][:args.limit]
    pending = [(t, n, p) for t, n in tasks for p in args.protocols]
    count = errors = 0
    last = time.monotonic()
    while pending:
        deferred = []
        for task, trial, proto in pending:
            path = destination(FOLDER, task, proto, str(trial))
            if path.exists():
                continue
            primary = destination(MAIN, task, proto, str(trial))
            if not primary.exists():
                deferred.append((task, trial, proto))
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                try:
                    start = time.monotonic()
                    print("begin", task.suite, task.key, trial, proto, flush=True)
                    evaluate(engine, task, trial, proto, identity, env, primary, path)
                    last = time.monotonic()
                    count += 1
                    print("done", task.key, trial, proto, round(last-start, 3), flush=True)
                except Exception:
                    traceback.print_exc()
                    errors += 1
                    if errors >= 2:
                        raise
        pending = deferred
        if not pending or time.monotonic()-last >= args.watch:
            break
        time.sleep(10)
    print("verified", count, "errors", errors, "waiting", len(pending))
    if errors:
        raise RuntimeError("Unverified input augmentations")


if __name__ == "__main__":
    main()
