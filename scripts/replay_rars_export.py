"""Replay the inference-only distribution on the original A800 integrity cases.

    bash scripts/run_rars_unified.sh exp 4 4 1 replay_rars_export.py collect --pack uj_runtime1
    python scripts/replay_rars_export.py compare --pack uj_runtime1

Collect sees only the same feature blocks and training labels as the public
entry points. Compare uses the immutable primary records in a separate run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import torch

import replay_rars as cat
import replay_rars_continuous as reg
from _rars_reg_run import _claim
from study_rars_reg_bank import ROOT


# ---- Treat the exact distribution bytes as part of every run identifier
ARMS = ("raw", "prior", "direct", "write", "late", "proposed")


def _bundle(folder: Path) -> tuple[ModuleType, str]:
    path = folder / "rars_frozen.zip"
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != json.loads((folder / "manifest.json").read_text())["sha256"]:
        raise ValueError("Mismatched package digest")
    sys.path.insert(0, str(path))
    import rars_frozen as api

    for name, module in sys.modules.items():
        if name.partition(".")[0] == "rars_frozen" and not module.__file__.startswith(str(path)+"/"):
            raise ValueError(("Import outside bundle", name))
    return api, h


def _classify(api: ModuleType, i: int, task: dict, arm: str, dest: Path, sha: str) -> None:
    x, y, q, split = cat.inputs(task)
    seed = cat.bench._seed(task["dataset"], split, 17)
    p = api.classify(x, y, q, seed=seed, arm=arm)
    wanted = 0 if arm == "direct" else (1 if len(p.classes) <= 10 else 2)
    if (p.native_passes != wanted or len(p.indices) != (len(y)+3)//4 or (np.diff(p.indices) <= 0).any()
            or not np.array_equal(p.classes, np.unique(y)) or not np.isfinite(p.logits).all()
            or not np.allclose(p.probabilities.sum(1), 1.)):
        raise ValueError("Incorrect order, classes, budget or predictions")
    receipt = dict(idx=i, dataset=task["dataset"], suite=task["suite"], split=split, seed=int(seed),
                   arm=arm, recipe="union", assigned=cat.fingerprint(torch.as_tensor(p.indices)), archive=sha,
                   passes=p.native_passes, logits=torch.as_tensor(p.logits), probs=torch.as_tensor(p.probabilities))
    tmp = dest.with_suffix(f".{os.getpid()}.partial")
    torch.save(receipt, tmp)
    os.link(tmp, dest)
    tmp.unlink()


def _regress(api: ModuleType, engine: object, task: reg.Task, proto: str, dest: Path, sha: str) -> None:
    tab, key = reg.inputs(task)
    seed = reg.seed_for(task.name, task.split, 17)
    n = reg.requested(task, proto)
    values = api.regress(tab.x, tab.y, tab.query, seed=seed, n_estimators=n, engine=engine)
    if not np.isfinite(values).all() or values.shape != (len(tab.query),):
        raise ValueError("Invalid means")
    tmp = dest.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("xb") as fp:
        np.savez(fp, values=values, seed=seed, inputs=key, requested=n, archive=sha)
    os.link(tmp, dest)
    tmp.unlink()


# ---- Disjoint locks and identical post-hoc comparators to the original public entry points
def _cases(folder: Path, limit: bool) -> list[tuple]:
    jobs = cat.manifest()
    chosen, tasks = cat.cases(), reg.cases()
    if len(chosen) != 11 or len(tasks) != 10:
        raise ValueError("Unexpected replay cases")
    if limit:
        chosen, tasks = chosen[:1], tasks[:1]
    return (
        [(i, jobs[i][0], arm, folder / f"c_{i}_{arm}.pt") for i in chosen for arm in ARMS] +
        [(None, t, p, folder / f"r_{t.key}_{p}.npz") for t in tasks for p in reg.PROTOCOLS]
    )


def _collect(api: ModuleType, cases: list[tuple], sha: str) -> None:
    engine = None
    for i, task, tag, path in cases:
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owner:
            if not owner or path.exists():
                continue
            print("begin", path.stem, flush=True)
            if i is not None:
                torch.set_num_threads(2)
                _classify(api, i, task, tag, path, sha)
            else:
                torch.set_num_threads(3)
                if engine is None:
                    engine = api.Frozen()
                _regress(api, engine, task, tag, path, sha)
            print("saved", path.stem, flush=True)
            torch.cuda.empty_cache()


def _compare(cases: list[tuple], sha: str, folder: Path) -> None:
    classes, continuous = [], []
    for i, task, tag, path in cases:
        if i is not None:
            if (torch.load(path, map_location="cpu", weights_only=True)["archive"] != sha
                    or not cat.compare(i, "union", tag, path)):
                raise ValueError(("Different classification bundle or missing outputs", path))
            classes.append(json.loads(path.with_suffix(".json").read_text()))
        else:
            with np.load(path, allow_pickle=False) as f:
                if f["archive"].item() != sha:
                    raise ValueError(("Different regression bundle", path))
            if reg._compare(task, tag, path):
                raise ValueError(("Missing regression record", path))
            continuous.append(dict(archive=sha, **json.loads(path.with_suffix(".json").read_text())))
    folder.mkdir(exist_ok=False)
    for key, records in (("classification", classes), ("regression", continuous)):
        pd.DataFrame(records).to_csv(folder / f"{key}.csv", index=False, lineterminator="\n")
    print("verified", len(classes), len(continuous), sha)


def main() -> None:
    """Rebuild and score in separate processes using the original replay cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "compare"))
    parser.add_argument("--pack", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not args.pack.isidentifier():
        raise ValueError("Use an existing artifact directory name")
    torch.set_float32_matmul_precision("highest")
    folder = ROOT / args.pack
    api, sha = _bundle(folder)
    dest = folder / "replay"
    dest.mkdir(exist_ok=True)
    cases = _cases(dest, args.pilot)
    if args.action == "collect":
        _collect(api, cases, sha)
    else:
        _compare(cases, sha, folder / ("pilot" if args.pilot else "verification"))


if __name__ == "__main__":
    main()
