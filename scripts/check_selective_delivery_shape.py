"""Dimension-only stress test before opening a fresh external evaluation.

    RUNNER=check_selective_delivery_shape GPUS=3 bash scripts/study_selective.sh a269_shape
    python scripts/check_selective_delivery_shape.py --name a269_shape --summary shape_269

Use independent synthetic categories and a one-million-row synthetic query.
Do not open any real table. Quality from this artificial fixture is meaningless
and is not written. Verify actual layer counts, support identity and memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd
import torch

import _selective_delivery as study
from study_selective_bound import _bounded


# ---- Worst query count, small support side and every classification output
POINTS = ("full", "stock", "p55", "fullunion", "bareunionpolar25", "dual25", "bareunionroot50")
DEFAULT = (25010, 1000000, 10, 10)


def _fixture(n: int, q: int, d: int, c: int) -> tuple:
    if min(n, q) < c or d < 1 or not 2 <= c <= 10:
        raise ValueError("Invalid artificial profile")
    rng = np.random.default_rng(629)
    x = pd.DataFrame(rng.integers(1, 14, size=(n + q, d), dtype=np.int32),
                     columns=[f"x{i}" for i in range(d)])
    labels = np.asarray([f"c{i}" for i in range(c)])
    train = labels[rng.permutation(np.arange(n) % c)]
    test = labels[rng.permutation(np.arange(q) % c)]
    return "0", x.iloc[:n], train, x.iloc[n:], test, np.arange(n), n + np.arange(q)


def _run(args: argparse.Namespace) -> None:
    folder = study.scale.RESULTS / args.name
    folder.mkdir(exist_ok=False)
    meta = dict(dims=DEFAULT, points=POINTS, torch=torch.__version__, device=torch.cuda.get_device_name(),
                hashes={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in [Path(__file__), Path(study.__file__), args.ckpt]})
    with (folder / "config.json").open("x") as fp:
        json.dump(meta, fp)
    batch = _fixture(*DEFAULT)
    tasks = []
    with _bounded():
        for point in POINTS:
            try:
                out = study._measure(args, point, 1069, batch, True)
                info = {k: out[k] for k in ("peak_mib", "cache_mib", "trace", "slots", "assigned")}
                tasks.append(dict(point=point, **info))
                print(point, info["slots"], round(info["peak_mib"], 1), flush=True)
            except Exception as exc:
                traceback.print_exc()
                tasks.append(dict(point=point, error=str(exc)[:400]))
                torch.cuda.empty_cache()
    frame = pd.DataFrame(tasks)
    frame.to_csv(folder / "shapes.csv", mode="x", index=False)
    if "error" in frame:
        raise ValueError("Failed dimension stress test")


def _verify(table: pd.DataFrame, n: int, q: int) -> None:
    if (tuple(table.point) != POINTS or "error" in table or not np.isfinite(table.peak_mib).all()
            or (table.peak_mib <= 0).any() or table.assigned.isna().any()):
        raise ValueError("Missing operating point, memory measurement or support ID")
    for row in table.itertuples():
        active = math.ceil(n * study._parse(row.point)[1] / 100)
        if active != row.slots:
            raise ValueError("Wrong support size")
        study._verify_trace(json.loads(row.trace), active, q)
    part = table[table.point.isin(["dual25", "bareunionpolar25", "fullunion"])]
    if part.assigned.nunique() != 1:
        raise ValueError("Mismatched posterior quarters")


def main() -> None:
    """Measure peak memory on the test device or verify all shape contracts."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.set_defaults(ckpt=study.scale.OFFICIAL, seed=42, target=8192)
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", n) for n in [args.name, args.summary or args.name]):
        p.error("Invalid run name")
    if args.shard or args.shards != 1:
        p.error("One device per shape")
    if not args.summary:
        _run(args)
        return
    if (study.native.LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Unsuccessful worker")
    data = pd.read_csv(study.native.RUNS / args.name / "shapes.csv")
    _verify(data, *DEFAULT[:2])
    dest = study.native.RUNS / args.summary
    dest.mkdir(exist_ok=False)
    data.to_csv(dest / "tables.csv", mode="x", index=False)
    data.drop(columns=["trace", "assigned"]).to_csv(dest / "summary.csv", mode="x", index=False)
    print("Verified", len(data), "synthetic capacity checks")


if __name__ == "__main__":
    main()
