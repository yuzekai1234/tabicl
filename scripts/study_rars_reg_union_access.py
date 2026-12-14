"""Nested two-fold reading and fixed-output factorial for regression.

    bash scripts/run_rars_unified.sh rdose1 4 4 1 study_rars_reg_union_access.py --watch 3600

Task, row ordering, seed, views, deep features and labels are fixed at the
primary support. No query outcomes or primary scores enter this driver.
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
from _rars_reg_data import CHECKSUM, SEEDS, Table, Task, inputs, seed_for
from _rars_reg_model import Frozen, stages, views
from _rars_reg_run import (
    PROTOCOLS, Prediction, _claim, destination, fingerprint, read_result, requested, versions, write_result,
)
from predict_rars_continuous import _endpoint, _message, digest
from study_rars_reg_access import ACCESS, ACCESS_SOURCES
from study_rars_reg_bank import ROOT, result_path, schedule
from study_rars_reg_banks import BANK, SOURCE, recover
from study_rars_reg_routes import ARCHIVE
from study_rars_reg_union import FILES, history

FOLDER = ROOT / "reg_union_access"
IDENTITY = FILES + ("study_rars_reg_access.py", "study_rars_reg_banks.py", "study_rars_reg_union_access.py")
CORE = ("prior", "reader", "late", "write", "fixed", "matched", "proposed")
CROSS = tuple(f"w{w}_o{o}" for w in ACCESS for o in ACCESS if w != o)
ARMS = ("subset",) + tuple(f"p{p}_{a}" for p in ACCESS for a in CORE) + CROSS


# ---- Charge each result as if all of its required computations were standalone
def work(notes: dict, name: str) -> tuple[Counter, Counter, bool, bool]:
    """Return reader and injection ledgers plus the native and second ICL flags."""
    if name == "subset":
        return Counter(), Counter(), True, False
    if name not in ARMS:
        raise ValueError(name)
    funds = Counter()
    first, op = name.split("_")
    p = int(first[1:])
    cross = first.startswith("w")
    o = int(op[1:]) if cross else p
    donor = cross or op in ("fixed", "matched")
    neural = op not in ("reader", "prior")
    change = neural and op != "late"
    for k in sorted({p, o}):
        include = ("omitted", "calibration")
        if k == o and op not in ("prior", "write"):
            include += ("refit",)
        for role in include:
            funds.update(notes["doses"][str(k)]["reader"][role])
    delta = Counter(notes["doses"][str(p)]["write"]) if change else Counter()
    return funds, delta, neural, donor


def bill(base: dict, notes: dict, name: str) -> dict:
    """Bill the width-donor pass only for analyses using another path's distribution."""
    read, write, native, donor = work(notes, name)
    result = dict(base) if native else {}
    if read:
        result["reader"] = read["matmul"]
    if write:
        result["write"] = write["matmul"]
    if donor:
        result["extra_icl"] = base["icl"] + base["decoder"]
    return result


# ---- Fixed view, joint injection, three independently measured widths
@torch.no_grad()
def exercise(
    engine: Frozen, table: Table, ids: np.ndarray, evidence: dict, cert: dict, count: int,
) -> Prediction:
    """Collect diagonal deployment scores and paired controls for every visible population."""
    features, before, base = [], [], Counter()
    native, written = [], {p: [] for p in ACCESS}
    costs = {p: Counter() for p in ACCESS}
    doses = {str(p): dict(cert[p], confidence=recipe.confidence(table.y[ids], evidence[p]), trace=[])
             for p in ACCESS}
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        features.append(view.x.size(1))
        base.update(stages(ctx.bill))
        before.append(digest(view.x, view.y, ctx.active, ctx.hidden))
        native.append(ctx.statistics())
        for p in ACCESS:
            record = doses[str(p)]
            d, cost = _message(ctx, evidence[p], record["confidence"], "proposed")
            costs[p].update(cost)
            written[p].append(ctx.statistics(d))
            record["trace"].append(digest(d))
            del d
        if before[-1] != digest(view.x, view.y, ctx.active, ctx.hidden):
            raise ValueError("Mutated native context")
        del ctx
    raw, width = _endpoint(native)
    state = {p: _endpoint(written[p]) for p in ACCESS}
    notes = dict(doses=doses, views=before, widths=width.tolist(), width_sha=digest(width))
    means = dict(subset=raw)
    for o in ACCESS:
        record = doses[str(o)]
        read = evidence[o]
        if record["evidence"] != digest(read.scores, read.order, read.refit, read.disagreement):
            raise ValueError("Changed evidence")
        value, sd = state[o]
        a0 = recipe.weight(width, read)
        a1 = recipe.weight(sd, read)
        record.update(write=dict(costs[o]), widths=sd.tolist(), width_sha=digest(sd), alpha0=digest(a0),
                      alpha1=digest(a1), weight_raw=float(a0.mean()), weight=float(a1.mean()))
        key = f"p{o}_"
        means[key+"reader"] = read.refit
        means[key+"prior"] = read.scores[len(ids):].cpu().numpy()
        means[key+"write"] = value
        means[key+"late"] = recipe.combine(raw, a0, read)
        means[key+"matched"] = recipe.combine(raw, a1, read)
        means[key+"proposed"] = recipe.combine(value, a1, read)
        for w in ACCESS:
            name = key+"fixed" if w == o else f"w{w}_o{o}"
            means[name] = recipe.combine(state[w][0], a0, read)
    if set(means) != set(ARMS):
        raise ValueError("Incomplete factorial")
    bills = {name: bill(base, notes, name) for name in means}
    prediction = Prediction(ids, means, bills, features, notes)
    prediction.validate(len(table.y), len(table.query), count)
    return prediction


def verify_archive(pred: Prediction, task: Task, proto: str, trial: int, key: str) -> None:
    """Match the earlier native quarter and all earlier restricted outputs."""
    main, old = read_result(history(task, proto, str(trial)))
    if (main["data_sha"] != key or main["checkpoint"] != CHECKSUM or not np.array_equal(pred.ids, old.ids)
            or not np.array_equal(pred.means["subset"], old.means["subset"]) or pred.features != old.features
            or pred.bills["subset"] != old.bills["subset"]):
        raise ValueError("Changed native representation")
    for pct in ACCESS:
        meta, other = read_result(destination(ARCHIVE / f"read{pct}_v2", task, proto, str(trial)))
        if (meta["code"] != SOURCE or meta["data_sha"] != key or not np.array_equal(other.ids, pred.ids)
                or other.features != pred.features or other.bills["subset"] != pred.bills["subset"]
                or not np.array_equal(other.means["subset"], pred.means["subset"])):
            raise ValueError(("Different deep pass", pct))
        for name in ("prior", "reader"):
            tag = f"p{pct}_{name}"
            if not np.array_equal(other.means[name], pred.means[tag]) or other.bills[name] != pred.bills[tag]:
                raise ValueError(("Mismatched historical measurement", tag))


def _run(
    task: Task, trial: int, proto: str, engine: Frozen, identity: str, env: dict, dst: Path,
) -> None:
    table, key = inputs(task)
    ids, readings, cert = recover(table, key, task, trial)
    count = requested(task, proto)
    pred = exercise(engine, table, ids, readings, cert, count)
    verify_archive(pred, task, proto, trial, key)
    info = dict(n=len(table.y), q=len(table.query), d=table.x.shape[1], task=asdict(task), requested=count,
                data_sha=key, part=str(trial), protocol=proto, checkpoint=CHECKSUM, precision="fp32",
                code_sha=identity, bank_sha=SOURCE, seed=seed_for(task.name, task.split, trial), versions=env,
                scores_sha={k: digest(v) for k, v in pred.means.items()})
    write_result(dst, info, pred)


def main() -> None:
    """Consume sealed observations under process locks, without any test labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--trials", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--watch", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if fingerprint(ACCESS_SOURCES) != SOURCE:
        raise RuntimeError("Changed measurement code")
    identity, env = fingerprint(IDENTITY), versions()
    engine = Frozen()
    errors = completed = 0
    plan = schedule(["formal"], tuple(args.trials))
    if args.reverse:
        plan.reverse()
    queue = [(t, i, p) for t, i in plan[:args.limit] for p in args.protocols]
    last = time.monotonic()
    while queue:
        waiting = []
        for task, trial, proto in queue:
            path = destination(FOLDER, task, proto, str(trial))
            if path.exists():
                continue
            if not result_path(BANK, task, trial).exists():
                waiting.append((task, trial, proto))
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            with _claim(path.with_suffix(".lock")) as held:
                if not held or path.exists():
                    continue
                start = time.monotonic()
                print("begin", proto, task.suite, task.key, trial, flush=True)
                try:
                    _run(task, trial, proto, engine, identity, env, path)
                    completed += 1
                    last = time.monotonic()
                    print("done", proto, task.key, trial, round(last - start, 3), flush=True)
                except Exception:
                    traceback.print_exc()
                    errors += 1
                    if errors >= 3:
                        raise
                torch.cuda.empty_cache()
        queue = waiting
        if not queue or time.monotonic() - last >= args.watch:
            break
        time.sleep(45)
    print("completed", completed, "errors", errors, "not_ready", len(queue), flush=True)
    if errors:
        raise RuntimeError("See failures above")


if __name__ == "__main__":
    main()
