"""Shared, label-blind execution and prediction files for the regression study.

Run on A800 via run_rars_reference.py or compare_rars_regression.py.
The two drivers may be launched independently, even in different sessions.
No metrics or test labels appear in the prediction files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import time
import traceback
from typing import Callable, Iterator

import numpy as np
import pandas as pd
import sklearn
import torch

from _rars_reg_data import CHECKSUM, RESULTS, Table, Task, digest_ids, inputs, tasks
from _rars_reg_model import Frozen


# ---- Fixed protocols and run identities
ROOT = Path(__file__).resolve().parent
BASE_FILES = (
    "_rars_reg_data.py", "_rars_reg_model.py", "_rars_reg_run.py", "_selective_neural_flops.py",
)
PROTOCOLS = ("single", "paper")
SUITES = ("tabarena", "talent")


def requested(task: Task, protocol: str) -> int:
    """Return the native estimator request. The realized count may be lower."""
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    return 1 if protocol == "single" else (8 if task.suite == "tabarena" else 32)


def experiment(name: str) -> Path:
    """Keep outputs in a single named directory beneath the configured root."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use a plain experiment name")
    return RESULTS / name


def destination(folder: Path, task: Task, protocol: str, part: str) -> Path:
    """One atomic file per split, protocol and independent sampling trial."""
    return folder / task.suite / task.key / f"{protocol}.{part}.npz"


def fingerprint(files: tuple[str, ...]) -> str:
    """Hash the executed scripts and Python implementations of the frozen model."""
    h = hashlib.sha256()
    package = ROOT.parent / "src/tabicl"
    paths = [ROOT / name for name in BASE_FILES + files]
    for directory in ("_sklearn", "_model"):
        paths.extend(sorted((package / directory).glob("*.py")))
    for path in paths:
        h.update(path.relative_to(ROOT.parent).as_posix().encode() + b"\x00")
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def versions() -> dict[str, str]:
    """Capture the execution environment without personal paths."""
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                pandas=pd.__version__, sklearn=sklearn.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name())


# ---- Serialize only estimates and independently checkable metadata
@dataclass
class Prediction:
    """One independent estimator run with its actual row order and view count."""

    ids: np.ndarray
    means: dict[str, np.ndarray]
    bills: dict[str, dict[str, int]]
    features: list[int]
    diagnostics: dict

    def validate(self, n: int, q: int, count: int) -> None:
        """Reject incomplete or invalid numerical results before publishing them."""
        if (self.ids.ndim != 1 or len(self.ids) != len(np.unique(self.ids))
                or self.ids.min() < 0 or self.ids.max() >= n):
            raise ValueError("Invalid support")
        if not (1 <= len(self.features) <= count) or min(self.features) <= 0:
            raise ValueError("Incomplete views")
        if not self.means or self.means.keys() != self.bills.keys():
            raise ValueError("Missing method")
        for method, values in self.means.items():
            if len(values) != q or values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"Invalid {method} output")
            costs = self.bills[method]
            if not costs or any(int(v) != v or v < 0 for v in costs.values()):
                raise ValueError(f"Invalid {method} bill")


def write_result(path: Path, info: dict, pred: Prediction) -> None:
    """Publish only a complete, flushed archive in the split's locked directory."""
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    meta = dict(**info, support_sha=digest_ids(pred.ids), k=len(pred.ids), features=pred.features,
                views=len(pred.features), bills=pred.bills, diagnostics=pred.diagnostics)
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("xb") as fp:
        np.savez(fp, metadata=json.dumps(meta, allow_nan=False, ensure_ascii=False), ids=pred.ids, **pred.means)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def read_result(path: Path) -> tuple[dict, Prediction]:
    """Load without pickle and verify array sizes, support identity and finiteness."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        pred = Prediction(f["ids"], {m: f[m] for m in meta["bills"]}, meta["bills"],
                          meta["features"], meta["diagnostics"])
    pred.validate(meta["n"], meta["q"], meta["requested"])
    if (meta["k"] != len(pred.ids) or meta["support_sha"] != digest_ids(pred.ids)
            or meta["views"] != len(pred.features)):
        raise ValueError(f"Corrupt support or view count in {path}")
    return meta, pred


@contextmanager
def _claim(path: Path) -> Iterator[bool]:
    # The A800 host uses Linux. Kernel locks release on an interrupted worker.
    import fcntl

    with path.open("a") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def arguments(description: str) -> argparse.ArgumentParser:
    """Construct the common command line, with all folds included by default."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", required=True, help="Fresh experiment name under RARS_RESULTS")
    p.add_argument("--suites", nargs="+", default=list(SUITES), choices=[*SUITES, "dev", "tune", "check"])
    p.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=PROTOCOLS)
    p.add_argument("--worker", type=int, default=0, help="Zero-based worker index")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--repeats", type=int, default=10, help="Number of complete 3-fold TabArena repeats")
    p.add_argument("--names", nargs="+", help="Optional exact task names for diagnostics")
    return p


def _schedule(args: argparse.Namespace) -> list[Task]:
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker")
    jobs = [t for s in args.suites for t in tasks(s, args.repeats) if not args.names or t.name in args.names]
    if not jobs:
        raise ValueError("Empty schedule")
    jobs.sort(key=lambda t: -t.size * max(requested(t, p) for p in args.protocols))
    # Each worker starts with a disjoint shard and then helps on unfinished splits.
    return jobs[args.worker::args.workers] + [t for i, t in enumerate(jobs) if i % args.workers != args.worker]


# ---- All scorers live outside this function
Driver = Callable[[Frozen, Table, Task, str, list[str]], Iterator[tuple[str, Prediction]]]


def run(
    args: argparse.Namespace,
    parts: tuple[str, ...],
    driver: Driver,
    files: tuple[str, ...],
    config: dict,
) -> None:
    """Predict without test labels. Resume matching files, never overwrite a previous run."""
    folder = experiment(args.out)
    jobs = _schedule(args)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    engine = Frozen(precision="fp32")
    base = dict(code=fingerprint(files), backbone=fingerprint(()), checkpoint=CHECKSUM, environment=versions(),
                config=config, precision="fp32")
    print(json.dumps(dict(run=args.out, tasks=len(jobs), **base)), flush=True)
    counts = Counter()
    for task in jobs:
        place = folder / task.suite / task.key
        place.mkdir(parents=True, exist_ok=True)
        with _claim(place / f".{parts[0]}.lock") as claimed:
            if not claimed:
                counts["other_worker"] += 1
                continue
            try:
                plan = {}
                for part in parts:
                    pending = []
                    for protocol in args.protocols:
                        path = destination(folder, task, protocol, part)
                        if path.exists():
                            old, _ = read_result(path)
                            if (old["task"] != asdict(task) or old["part"] != part or old["protocol"] != protocol
                                    or any(old[k] != v for k, v in base.items())):
                                raise ValueError(f"Different experiment in {path}")
                            counts["cached"] += 1
                        else:
                            pending.append(protocol)
                    if pending:
                        plan[part] = pending
                if not plan:
                    continue
                table, data_id = inputs(task)
                n, q = len(table.y), len(table.query)
                for part, pending in plan.items():
                    start = time.monotonic()
                    completed = []
                    for protocol, pred in driver(engine, table, task, part, pending):
                        if protocol not in pending or protocol in completed:
                            raise ValueError("Unexpected protocol output")
                        count = requested(task, protocol)
                        pred.validate(n, q, count)
                        info = dict(**base, task=asdict(task), part=part, protocol=protocol, requested=count,
                                    data_sha=data_id, n=n, q=q, d=table.x.shape[1])
                        write_result(destination(folder, task, protocol, part), info, pred)
                        completed.append(protocol)
                        counts["written"] += 1
                        print(json.dumps(dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol,
                                              part=part, views=len(pred.features), n=n, q=q, k=len(pred.ids),
                                              elapsed=round(time.monotonic() - start, 3))), flush=True)
                    if completed != pending:
                        raise ValueError("Missing protocol")
            except Exception:
                counts["failed"] += 1
                print("FAILED", task, flush=True)
                traceback.print_exc()
                torch.cuda.empty_cache()
    print(json.dumps(dict(counts=counts)), flush=True)
    if counts["failed"]:
        raise SystemExit(1)
