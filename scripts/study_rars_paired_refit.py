"""Measure the impact of adding all selected rows, using only training receivers.

    bash scripts/run_rars_unified.sh upfc1 4 4 3 study_rars_paired_refit.py --kind class
    bash scripts/run_rars_unified.sh upfr1 4 4 1 study_rars_paired_refit.py --kind regression

The measurements include selected labels and therefore can only calibrate
queries, never the selected rows. They do not contain any validation rows.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch import Tensor

from _rars_lab import RUNS, large_fit
from _rars_reg_data import Task, inputs
from _rars_reg_run import _claim, fingerprint
from _rars_reg_sources import evaluate_sources
from compare_selective_paper import _bounded
from predict_rars_continuous import digest
from study_rars_block_reads import FILES, NAMES, _features, _partition
from study_rars_compact import bank_inputs
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection


BANK = ROOT / "upair_bank"
CODE = fingerprint((*FILES, "study_rars_paired_refit.py", "study_rars_block_reads.py"))


# ---- Strictly nested references, same omitted row order
def _path(group: str | Task, index: int) -> Path:
    if isinstance(group, str):
        if group not in NAMES or index not in range(238):
            raise ValueError("Only internal classification inputs")
        return BANK / group / f"{index}.pt"
    if group.suite not in ("dev", "tune"):
        raise ValueError("Only internal regression inputs")
    return result_path(BANK, group, index)


def split(ids: Tensor, n: int, folds: tuple[Tensor, ...]) -> list[tuple]:
    """Append all of A, with no other change to the previous U references."""
    mask = torch.ones(n, dtype=torch.bool, device=ids.device)
    mask[ids] = False
    outside = torch.where(mask)[0]
    if len(outside)+len(ids) != n or len(ids) != (n+3)//4 or any(i.device != ids.device for i in folds):
        raise ValueError("Wrong support")
    records = []
    for keep, hold in _partition(folds, len(outside)):
        src = torch.cat((outside[keep], ids))
        target = outside[hold]
        if not torch.equal(torch.cat((src, target)).sort().values, torch.arange(n, device=ids.device)):
            raise ValueError("Receiver label in reference")
        records.append((src, target, hold, digest(keep, hold)))
    return records


def _discrete(panel: str, index: int) -> dict:
    data = torch.load(RUNS / panel / f"{index}.pt", weights_only=True, map_location="cpu")
    meta = data["meta"]
    x, labels, ids = (data[k].cuda() for k in ("x", "labels", "ids"))
    _, u, _, folds = bank_inputs(x.float(), labels, x[:0].float(), ids, meta["seed"])
    costs, subsets, sizes, results = [], [], [], []
    with large_fit(meta):
        for source, recv, hold, fingerprint_u in split(ids, len(labels), folds):
            part = {}
            groups = _features(x[source].float(), labels[source], x[recv].float(), meta["c"], meta["seed"], part)
            if not results:
                results = [torch.empty((len(u), *g.shape[1:]), dtype=g.dtype) for g in groups]
            for a, b in zip(results, groups, strict=True):
                a[hold.cpu()] = b.cpu()
            sizes.append(len(hold))
            costs.append(part)
            subsets.append(fingerprint_u)
            del groups
    if any(not torch.isfinite(g).all() for g in results):
        raise ValueError("Nonfinite measurements")
    return dict(key=meta["key"], assigned=meta["assigned"], ids=ids.cpu(), trial=meta["trial"], code=CODE,
                costs=costs, subsets=subsets, sizes=sizes, seed=meta["seed"], values=results)


def _continuous(task: Task, trial: int) -> dict:
    table, key = inputs(task)
    ids, evidence, basis, _ = recover(table, key, task, trial, "cpu")
    other, seed = selection(table, task, trial)
    if not np.array_equal(ids, other):
        raise ValueError("Different ordered support")
    n = len(table.y)
    order = np.random.default_rng(seed+707).permutation(n-len(ids))
    folds = torch.from_numpy(order).tensor_split(3)
    calibration = basis.new_empty((n-len(ids), basis.size(1)))
    costs, subsets, sizes = [], [], []
    for source, recv, hold, fingerprint_u in split(torch.from_numpy(ids), n, folds):
        # A temporary query frame contains only held-out training features.
        local = replace(table, query=table.x.iloc[recv.numpy()].reset_index(drop=True))
        outputs, work = evaluate_sources(local, source.numpy(), ids[:0], seed, "cuda")
        if list(outputs) != list(evidence.weights):
            raise ValueError("Different regression feature order")
        calibration[hold] = torch.stack(list(outputs.values()), 1).cpu()
        costs.append(work)
        subsets.append(fingerprint_u)
        sizes.append(len(hold))
    if not torch.isfinite(calibration).all():
        raise ValueError("Nonfinite measurements")
    return dict(key=key, ids=torch.from_numpy(ids), trial=trial, code=CODE, seed=seed,
                costs=costs, subsets=subsets, sizes=sizes, values=[calibration], names=list(evidence.weights))


def paired(group: str | Task, index: int, key: str, trial: int, ids: Tensor, n: int, previous: dict | None) -> dict:
    """Retrieve only measurements on the training complement."""
    info = torch.load(_path(group, index), weights_only=True, map_location="cpu")
    if (info["code"] != CODE or info["key"] != key or info["trial"] != trial
            or not torch.equal(info["ids"], ids.cpu()) or len(ids) != (n+3)//4
            or len(info["costs"]) != 3 or len(set(info["subsets"])) != 3 or sum(info["sizes"]) != n-len(ids)
            or any(len(t) != n-len(ids) for t in info["values"])):
        raise ValueError("Changed draws or populations")
    if previous is not None and any(previous[a] != info[a] for a in ("subsets", "seed", "trial", "sizes")):
        raise ValueError("Reference pairing changed")
    return info


# ---- Multi-GPU workers claim one training problem at a time
@torch.no_grad()
def main() -> None:
    """Build only the requested training-only panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("class", "regression", "both"))
    parser.add_argument("--draws", nargs="+", type=int, default=[1, 2, 3], choices=range(1, 7))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    classification = [(NAMES[t-1], j) for j in range(238) for t in args.draws]
    regression = schedule(["internal"])
    if args.pilot:
        classification = [(NAMES[args.draws[0]-1], i) for i in (237, 81, 0)]
        regression = [regression[-1], regression[10], regression[0]]
    jobs = (classification if args.kind != "regression" else [])+(regression if args.kind != "class" else [])
    failures = 0
    with _bounded():
        for group, i in (reversed(jobs) if args.reverse else jobs):
            path = _path(group, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                start = time.monotonic()
                try:
                    value = _discrete(group, i) if isinstance(group, str) else _continuous(group, i)
                    atomic(value, path)
                    print(path.parent.name, path.name, value["sizes"],
                          round(time.monotonic()-start, 2), flush=True)
                    del value
                except Exception:
                    print("failed", path, flush=True)
                    traceback.print_exc()
                    failures += 1
                    if failures >= 2:
                        raise
                torch.cuda.empty_cache()
    if failures:
        raise RuntimeError("Review missing records")


if __name__ == "__main__":
    main()
