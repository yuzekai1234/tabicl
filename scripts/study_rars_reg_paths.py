"""Diagnostic intervention ledger in the two official A800 regression protocols.

    bash scripts/run_rars_unified.sh rp01 4 4 1 study_rars_reg_paths.py --protocols paper single

No query target reader is imported. Archive the same selected rows, frozen
trajectories, fusion donors and label-free attention probes before scoring.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_path_formal import PATHS, paths, pool
from _rars_reg_data import CHECKSUM, SEEDS, Task, file_hash, inputs, seed_for
from _rars_reg_model import Frozen, _stats, views
from _rars_reg_run import (
    PROTOCOLS, _claim, destination, fingerprint, read_result, requested, versions,
)
from predict_rars_continuous import _endpoint, digest
from study_rars_reg_bank import ROOT, SOURCE, recover, schedule
from study_rars_reg_union import FILES as MAIN_FILES, FOLDER as MAIN


# ---- Save one small attention sample per trial and all query predictions, including the mixture donors
FOLDER = ROOT / "reg_union_paths"
FILES = MAIN_FILES + ("study_rars_reg_paths.py", "_rars_path_formal.py", "_rars_routes.py")


def save(path: Path, info: dict, arrays: dict[str, np.ndarray]) -> None:
    """Publish a complete immutable result. Reject any non-finite counterfactual."""
    if path.exists():
        raise FileExistsError(path)
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite attention path")
    meta = dict(info, hashes={k: digest(x) for k, x in arrays.items()})
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as stream:
        np.savez(stream, metadata=json.dumps(meta, allow_nan=False, ensure_ascii=False), **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp, path)
    tmp.unlink()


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
    rows = {name: [] for name in PATHS}
    widths, trace, probes = [], [], []
    k = len(ids)
    scale = None
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        widths.append(view.x.size(1))
        before = digest(view.x, view.y, ctx.active, ctx.hidden)
        field = recipe.continuous(view.mean, view.scale, read, reliability)
        delta = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)[None]
        trace.append([before, digest(delta)])
        if scale is None:
            scale = [view.mean, view.scale]
        if scale != [view.mean, view.scale]:
            raise ValueError("Target transform changed between views")

        def finish(raw: torch.Tensor) -> torch.Tensor:
            with torch.autocast(raw.device.type, enabled=False):
                quantiles = raw[0, k:].float()
                return torch.stack((_stats(quantiles), quantiles.std(dim=-1))).double().cpu()

        moments = torch.stack((view.y, view.y.square()), -1)
        data, probe = paths(engine.model.icl_predictor, ctx.active, ctx.hidden, delta, moments, finish,
                            engine.cfg.ICL_CONFIG.use_amp)
        probes.append(probe)
        for name in PATHS:
            value, spread = data[name]
            rows[name].append((view.restore(value), spread.numpy()*view.scale))
        if before != digest(view.x, view.y, ctx.active, ctx.hidden):
            raise ValueError("Changed row or native prefix")
        del ctx, delta, data
    if original != digest(ids, read.order, read.scores, read.refit, read.disagreement):
        raise ValueError("Changed evidence")
    endpoints = {name: _endpoint(state) for name, state in rows.items()}
    raw, sd = endpoints["off"]
    joined, sd1 = endpoints["on"]
    a, b = recipe.weight(sd, read), recipe.weight(sd1, read)
    checks = dict(subset=raw, write=joined, late=recipe.combine(raw, a, read), fixed=recipe.combine(joined, a, read),
                  matched=recipe.combine(raw, b, read), proposed=recipe.combine(joined, b, read), reader=read.refit)
    meta, ref = read_result(primary)
    rec = ref.diagnostics
    if (meta["data_sha"] != key or meta["checkpoint"] != CHECKSUM or meta["part"] != str(trial)
            or meta["protocol"] != proto or meta["task"]["name"] != task.name
            or meta["seed"] != seed_for(task.name, task.split, trial) or meta["bank_sha"] != SOURCE
            or not np.array_equal(ids, ref.ids) or widths != ref.features or len(ids) != (len(table.y)+3)//4
            or rec["trace"] != trace or rec["evidence"] != original or rec["alpha0"] != digest(a)
            or rec["alpha1"] != digest(b) or rec["sd_hash"] != digest(sd, sd1)):
        raise ValueError("Natural endpoint metadata mismatch")
    if any(not np.array_equal(v, ref.means[key]) for key, v in checks.items()):
        raise ValueError("Natural prediction drift")
    arrays = dict(support=ids, responses=np.stack([endpoints[n][0] for n in PATHS]), alpha0=a, alpha1=b,
                  reader=read.refit, train_y=table.y[ids], **pool(probes))
    info = dict(n=len(table.y), q=len(table.query), d=table.x.shape[1], task=asdict(task), requested=count,
                data_sha=key, part=str(trial), protocol=proto, checkpoint=CHECKSUM, precision="fp32",
                code_sha=identity, bank_sha=SOURCE, seed=meta["seed"], versions=env, main_sha=file_hash(primary),
                features=widths, scale=scale, trace=trace, evidence=original, arms=PATHS)
    save(path, info, arrays)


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
        raise RuntimeError("Unverified attention interventions")


if __name__ == "__main__":
    main()
