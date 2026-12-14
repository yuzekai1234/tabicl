"""Recreate nested, target-blind regression banks in the current worktree.

    bash scripts/run_rars_unified.sh regread01 4 4 1 study_rars_reg_banks.py

The original two-fold reader is run unchanged. Verify it against the archived
observations, then seal its extra support coordinates for the new operator.
"""

from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

from _rars_reg_data import SEEDS, Table, Task, digest_ids, inputs
from _rars_reg_reader import Evidence
from _rars_reg_run import _claim, destination, fingerprint, read_result
from predict_rars_continuous import digest
from study_rars_reg_access import ACCESS, ACCESS_SOURCES, limit_table, read_access, visible_rows
from study_rars_reg_bank import ROOT, atomic, result_path, schedule, selection
from study_rars_reg_routes import ARCHIVE

SOURCE = "b3e02ac162d480628ac84494bcbc239e2fbd7d0f568795cf23286d2d3a58d41d"
BANK = ROOT / "reg_access_bank"


# ---- Verify the older primary reader without using scores or outcomes
def _compute(task: Task, trial: int) -> dict:
    table, key = inputs(task)
    ids, seed = selection(table, task, trial)
    result = dict(data=key, key=task.key, seed=seed, source=SOURCE, ids=torch.from_numpy(ids))
    prev = ids
    order = np.random.default_rng(seed + 143).permutation(len(ids))
    for pct in ACCESS:
        limited, active, rows = limit_table(table, ids, seed, pct)
        if not np.array_equal(rows[active], ids) or not np.array_equal(rows[np.searchsorted(rows, prev)], prev):
            raise ValueError("Non-nested training population")
        prev = rows
        read = read_access(limited, active, seed)
        file = destination(ARCHIVE / f"read{pct}_v2", task, "single", str(trial))
        meta, old = read_result(file)
        if (meta["code"] != SOURCE or meta["data_sha"] != key or not np.array_equal(old.ids, ids)
                or not np.array_equal(read.order.cpu().numpy(), order)):
            raise ValueError("Source, input, order or selection mismatch")
        target = dict(seed=seed, trial=trial, visible=len(rows), visible_sha=digest_ids(rows), risk=read.risk,
                      reader=read.costs, coefficients=read.weights)
        for name, value in target.items():
            if old.diagnostics[name] != value:
                raise ValueError(("Historical calibration changed", pct, name))
        if (not np.array_equal(read.scores[len(ids):].cpu().numpy(), old.means["prior"])
                or not np.array_equal(read.refit, old.means["reader"])):
            raise ValueError("Different previous query measurement")
        signature = digest(read.scores, read.order, read.refit, read.disagreement)
        result[pct] = dict(**target, evidence=signature, scores=read.scores.cpu(), order=read.order.cpu(),
                           refit=torch.from_numpy(read.refit), disagreement=torch.from_numpy(read.disagreement))
        print("bank", task.key, trial, pct, flush=True)
    return result


def recover(table: Table, key: str, task: Task, trial: int) -> tuple[np.ndarray, dict, dict]:
    """Read and authenticate the three surveys. Never inspect query labels."""
    ids, seed = selection(table, task, trial)
    obj = torch.load(result_path(BANK, task, trial), map_location="cpu", weights_only=True)
    if ((key, task.key, seed, SOURCE) != tuple(obj[n] for n in ("data", "key", "seed", "source"))
            or not np.array_equal(ids, obj["ids"].numpy())):
        raise ValueError("Inconsistent task or training population")
    evidence, certificates = {}, {}
    for pct in ACCESS:
        d = obj[pct]
        rows = visible_rows(len(table.y), ids, seed, pct)
        if len(rows) != d["visible"] or digest_ids(rows) != d["visible_sha"]:
            raise ValueError("Different dose")
        sig = digest(d["scores"], d["order"], d["refit"], d["disagreement"])
        if sig != d["evidence"] or not torch.equal(d["order"], obj[25]["order"]):
            raise ValueError("Inconsistent dependent coordinates or changed folds")
        evidence[pct] = Evidence(d["scores"].cuda(), d["order"].cuda(), d["refit"].numpy(),
                                 d["disagreement"].numpy(), d["risk"], d["coefficients"], d["reader"])
        certificates[pct] = {k: v for k, v in d.items() if not isinstance(v, torch.Tensor)}
    return ids, evidence, certificates


# ---- One atomic ticket per draw
def main() -> None:
    """Share the expensive observation pass across protocols and interventions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if fingerprint(ACCESS_SOURCES) != SOURCE:
        raise RuntimeError("Original reader source drift")
    count = errors = 0
    queue = schedule(["formal"], tuple(args.trials))
    if args.reverse:
        queue.reverse()
    for task, trial in queue[:args.limit]:
        path = result_path(BANK, task, trial)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.monotonic()
            print("begin", task.suite, task.name, task.split, trial, flush=True)
            try:
                atomic(_compute(task, trial), path)
                count += 1
                print("done", task.key, trial, round(time.monotonic() - start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
                if errors >= 3:
                    break
            torch.cuda.empty_cache()
    print("completed", count, "errors", errors)
    if errors:
        raise RuntimeError("See failures above")


if __name__ == "__main__":
    main()
