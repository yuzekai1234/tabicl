"""Replay the continuous public API, without any query labels or cached measurements.

    python scripts/replay_rars_continuous.py collect
    python scripts/replay_rars_continuous.py compare

Use seed 17 and shortest, middle, longest, narrowest and widest from each
benchmark. Select before opening any earlier predictions. A pending comparison
can be resumed once the corresponding benchmark task is complete.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from _rars_reg_data import Task, inputs, seed_for, tasks
from _rars_reg_model import Frozen
from _rars_reg_run import PROTOCOLS, destination, read_result, requested
from predict_rars_continuous import digest, predict_rars
from study_rars_reg_bank import ROOT
from study_rars_reg_union import FOLDER

OUT = ROOT / "replay_reg_union"


# ---- Select from input geometry only
def cases() -> list[Task]:
    """Use the first official split of each dataset, including capped native views."""
    selected = []
    for suite in ("tabarena", "talent"):
        items = [t for t in tasks(suite) if t.split in ("test", "r0f0")]
        shapes = {}
        for task in items:
            data, _ = inputs(task)
            shapes[task] = data.x.shape
        by_n = sorted(items, key=lambda t: (shapes[t][0], t.key))
        by_d = sorted(items, key=lambda t: (shapes[t][1], t.key))
        selected.extend((by_n[0], by_n[len(items)//2], by_n[-1], by_d[0], by_d[-1]))
    return list(dict.fromkeys(selected))


def _predict(task: Task, proto: str, path: Path, engine: Frozen) -> None:
    table, key = inputs(task)
    seed = seed_for(task.name, task.split, 17)
    count = requested(task, proto)
    value = predict_rars(table.x, table.y, table.query, seed=seed, n_estimators=count, engine=engine)
    if not np.isfinite(value).all() or value.shape != (len(table.query),):
        raise ValueError("Invalid prediction")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as fp:
        np.savez(fp, values=value, inputs=key, seed=seed, requested=count)
    os.link(tmp, path)
    tmp.unlink()


def _compare(task: Task, proto: str, path: Path) -> int:
    ref = destination(FOLDER, task, proto, "17")
    if not path.exists() or not ref.exists():
        print("pending", task.key, proto, flush=True)
        return 1
    meta, pred = read_result(ref)
    with np.load(path, allow_pickle=False) as record:
        if (record["inputs"].item() != meta["data_sha"] or record["seed"].item() != meta["seed"]
                or record["requested"].item() != meta["requested"]):
            raise ValueError("Different trial inputs")
        out = record["values"]
        difference = float(np.abs(out-pred.means["proposed"]).max())
        if difference or digest(out) != meta["scores_sha"]["proposed"]:
            raise ValueError(("Standalone mean mismatch", task.key, proto, difference))
    data = dict(suite=task.suite, name=task.name, split=task.split, protocol=proto, seed=meta["seed"],
                n=meta["n"], q=meta["q"], d=meta["d"], k=meta["k"], views=meta["views"],
                data_sha=meta["data_sha"], prediction_sha=digest(out), maximum=difference)
    target = path.with_suffix(".json")
    if target.exists():
        if json.loads(target.read_text()) != data:
            raise ValueError("Inconsistent prior replay")
    else:
        with target.open("x") as fp:
            json.dump(data, fp, allow_nan=False)
    print("identical", task.name, proto, flush=True)
    return 0


def main() -> None:
    """Predict before looking up archives. No benchmark identifier is passed to the estimator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "compare"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid partition")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True)
    engine = Frozen() if args.action == "collect" else None
    pending = 0
    for task in cases()[args.worker::args.workers]:
        for proto in PROTOCOLS:
            path = OUT / f"{task.key}_{proto}.npz"
            if args.action == "collect":
                if not path.exists():
                    print("begin", task.name, proto, flush=True)
                    _predict(task, proto, path, engine)
            else:
                pending += _compare(task, proto, path)
            torch.cuda.empty_cache()
    print("missing", pending, flush=True)


if __name__ == "__main__":
    main()
