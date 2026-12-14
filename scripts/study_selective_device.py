"""Check numerical and categorical parity before measuring an alternative first view.

    RUNNER=study_selective_device GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a130_device
    python scripts/study_selective_device.py --name a130_device --summary st130_device

Use exactly the development training table and all validation feature rows.
This isolates conversion, scaling and device delivery. It does not include
a classifier, weights or prediction. No validation labels are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from _selective_splits import LONGDEV
from benchmark_selective_scale import RESULTS, _tables
from tabicl._sklearn.preprocessing import EnsembleGenerator, TransformToNumerical
from tabicl.selective._device_table import ColumnCodes, DeviceScale


# ---- Each configuration starts from the original training table
LOGS = Path("/data/yzk/tabicl/logs/selective")
OPTIONS = ("official", "device", "codes")


def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _trial(x, y: np.ndarray, q, option: str) -> tuple:
    device = torch.device("cuda:0")
    t0 = _now()
    if option == "official":
        encoder = TransformToNumerical()
        train = encoder.fit_transform(x)
        t1 = _now()
        prep = EnsembleGenerator(classification=True, n_estimators=1, random_state=42).fit(train, y)
        ((train, _),) = prep.transform(X=None, mode="train").values()
        values = torch.as_tensor(train[0], dtype=torch.float32, device=device)
        t2 = _now()
        query = next(iter(prep.transform(encoder.transform(q), mode="test").values()))[0][0]
        target = torch.as_tensor(query, dtype=torch.float32, device=device)
        fast = False
    else:
        encoder = ColumnCodes(option == "codes")
        train = encoder.fit_transform(x)
        t1 = _now()
        prep, values = DeviceScale.fit(train, 4., device)
        t2 = _now()
        target = prep.transform(encoder.transform(q))
        fast = encoder.fallback is None
    t3 = _now()
    metrics = dict(convert_ms=1000 * (t1 - t0), scale_ms=1000 * (t2 - t1), query_ms=1000 * (t3 - t2),
                   total_ms=1000 * (t3 - t0), fast=fast, width=values.size(1))
    return metrics, values, target


def _measure(args: argparse.Namespace, name: str) -> list[dict]:
    _, train, labels, queries, *_ = next(_tables(args, dict(dataset=name)))
    y = LabelEncoder().fit_transform(labels)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, support, target = _trial(train, y, queries, "official")
        for rep in range(-1, args.repeats):
            for option in np.random.default_rng(rep + 15).permutation(OPTIONS):
                record, x, q = _trial(train, y, queries, option)
                if rep < 0:
                    continue
                if q.shape != target.shape or x.shape != support.shape:
                    raise ValueError("Mismatched canonical column filter")
                error = torch.cat(((x - support).abs(), (q - target).abs()))
                rows.append(dict(dataset=name, method=option, rep=rep, **record,
                                 max_abs=float(error.max()), mean_abs=float(error.mean()),
                                 mismatches=int((error > 1e-5).sum()), different=int((error != 0.).sum()),
                                 entries=error.numel()))
        print(name, rows[-1], flush=True)
    return rows


def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete device audit")
    raw = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / args.name).glob("device_*.csv"))])
    if (set(raw.dataset) != set(LONGDEV) or set(raw.method) != set(OPTIONS)
            or raw.duplicated(["dataset", "method", "rep"]).any() or raw.isna().any().any()
            or not (raw.groupby(["dataset", "method"]).size() == args.repeats).all()
            or len(raw) != len(LONGDEV) * len(OPTIONS) * args.repeats):
        raise ValueError("Incomplete observations")
    tables = raw.groupby(["dataset", "method"], as_index=False).median(numeric_only=True)
    reference = tables[tables.method == "official"].set_index("dataset")
    tables["speed"] = tables.dataset.map(reference.total_ms) / tables.total_ms
    root = RESULTS / args.summary
    root.mkdir(exist_ok=False)
    tables.to_csv(root / "tables.csv", index=False, mode="x")
    raw.to_csv(root / "runs.csv", index=False, mode="x")
    print("Audited", len(tables), "column transformations")


def main() -> None:
    """Run canonical support and query preprocessing checks."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or args.repeats < 1):
        p.error("Unexpected run name, shard or repeats")
    if args.summary:
        _summarize(args)
        return
    args.suite, args.seed, args.query_cap, args.train_cap = "longdev", 42, 0, 0
    folder = RESULTS / args.name
    folder.mkdir(exist_ok=True)
    records = []
    for name in LONGDEV[args.shard::args.shards]:
        records.extend(_measure(args, name))
    pd.DataFrame(records).to_csv(folder / f"device_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
