"""Read the seven extra UCI tasks on A800 without changing archive contents.

    python scripts/_selective_uci.py --manifest uci_260

Run after fetch_selective_uci.ps1 and upload of the seven named files only.
No model or score is used in this check. See docs/selective_uci.md for the
original authors, license, exact splits and motivation for the additional set.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from eval_selective import RESULTS


# ---- Exact source archives and task metadata
SOURCE = Path(__file__).resolve().parents[1] / "_tmp_scripts/rars_uci"
SPLIT_SEED = 20261213
DIGESTS = {
    2: "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    26: "81cc51ce1556f1f927bf0d6f3f16f61e277bb8647c5a49426d272b792a30a205",
    31: "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d",
    158: "c18333f541b344effb8f446c30f398634d1d045e7b991f3c3399e69af940c4c9",
    199: "af4573ca81797ca1c5bfc623f0fdf26ed07e626e2717c322224f96e8795f8752",
    229: "8556117952ed3f23231e8bb10ef5dec037f30f632c71aaf0b5fa16e6493002e7",
    367: "5bf3d2fe75c55ffba506f4aaee0d88684aa8e651f622ff32a0ec7928ae476717",
}


@dataclass(frozen=True)
class Task:
    """One immutable source and its native classification task."""

    code: int
    rows: int
    features: int
    classes: int
    support: int = 0

    @property
    def split(self) -> str:
        return "files" if self.support else f"stratified-{SPLIT_SEED}"


TASKS = {
    "Adult": Task(2, 48842, 14, 2, 32561),
    "Connect4": Task(26, 67557, 42, 3),
    "Covertype": Task(31, 581012, 54, 7),
    "PokerHand": Task(158, 1025010, 10, 10, 25010),
    "MiniBooNE": Task(199, 130064, 50, 2),
    "SkinSegmentation": Task(229, 245057, 3, 2),
    "Dota2": Task(367, 102944, 116, 2, 92650),
}


def _archive(name: str) -> Path:
    task = TASKS[name]
    path = SOURCE / f"uci_{task.code}.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[task.code]:
        raise ValueError(f"Unexpected archive for {name}")
    return path


def _frame(contents: bytes, target: int = -1, **kwargs) -> tuple[pd.DataFrame, np.ndarray]:
    table = pd.read_csv(BytesIO(contents), header=None, **kwargs)
    y = table.pop(table.columns[target])
    if y.isna().any():
        raise ValueError("Missing outcome")
    labels = y.astype(str).str.strip().str.removesuffix(".").to_numpy(dtype=str)
    table.columns = [f"feature_{j}" for j in range(table.shape[1])]
    return table, labels


def _events(data: bytes) -> tuple[pd.DataFrame, np.ndarray]:
    header, rest = data.split(b"\n", 1)
    signal, background = map(int, header.split())
    if min(signal, background) <= 0:
        raise ValueError("Missing event class")
    x = pd.read_csv(BytesIO(rest), sep=r"\s+", header=None, dtype=np.float32)
    y = np.repeat(["signal", "background"], [signal, background])
    if len(x) != len(y):
        raise ValueError("MiniBooNE class counts do not cover all events")
    x.columns = [f"feature_{j}" for j in range(x.shape[1])]
    return x, y


def _read(code: int, f: ZipFile) -> list[tuple[pd.DataFrame, np.ndarray]]:
    if code == 2:
        return [
            _frame(f.read(name), skipinitialspace=True, na_values=["?"], comment="|")
            for name in ["adult.data", "adult.test"]
        ]
    if code == 26:
        # UNIX compress, not a gzip stream. Read a named member through stdin.
        data = subprocess.run(["gzip", "-cd"], input=f.read("connect-4.data.Z"), check=True, capture_output=True)
        return [_frame(data.stdout)]
    if code == 31:
        return [_frame(gzip.decompress(f.read("covtype.data.gz")))]
    if code == 158:
        return [_frame(f.read("poker-hand-" + name + ".data")) for name in ("training-true", "testing")]
    if code == 199:
        return [_events(f.read("MiniBooNE_PID.txt"))]
    if code == 229:
        return [_frame(f.read("Skin_NonSkin.txt"), sep=r"\s+")]
    if code == 367:
        return [_frame(f.read("dota2" + name + ".csv"), 0) for name in ("Train", "Test")]
    raise ValueError("Unregistered dataset")


# ---- File splits take precedence. One stratified shuffle for each single file.
def _split(task: Task, frames: list[tuple[pd.DataFrame, np.ndarray]]) -> tuple:
    if (sum(len(y) for _, y in frames) != task.rows or len(frames) != 1 + int(task.support > 0)
            or any(x.shape != (len(y), task.features) for x, y in frames)):
        raise ValueError("Feature or source row count changed")
    if task.support:
        (xtr, ytr), (xte, yte) = frames
        if len(ytr) != task.support or list(xtr.columns) != list(xte.columns):
            raise ValueError("Native file split changed")
        tr, te = np.arange(len(ytr)), np.arange(len(ytr), task.rows)
    else:
        x, y = frames[0]
        tr, te = train_test_split(np.arange(len(y)), test_size=.2, random_state=SPLIT_SEED, stratify=y)
        xtr, ytr, xte, yte = x.iloc[tr], y[tr], x.iloc[te], y[te]
    if (len(np.unique(ytr)) != task.classes or not np.isin(yte, np.unique(ytr)).all()
            or not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(task.rows))):
        raise ValueError("Missing support classes or non-partitioning row indices")
    return task.split, xtr, ytr, xte, yte, tr, te


def load_task(name: str) -> tuple:
    """Load one immutable UCI task with full train and test rows."""
    task = TASKS[name]
    with ZipFile(_archive(name)) as z:
        return _split(task, _read(task.code, z))


def _signature(tr: np.ndarray, te: np.ndarray) -> str:
    h = hashlib.sha256()
    for ids in (tr, te):
        h.update(np.asarray([len(ids)], dtype="<i8").tobytes())
        h.update(np.asarray(ids, dtype="<i8").tobytes())
    return h.hexdigest()


def main() -> None:
    """Save shape and split integrity metadata before scoring."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.manifest):
        p.error("Invalid manifest name")
    rows = []
    for name, task in TASKS.items():
        split, x, y, q, _, tr, te = load_task(name)
        row = dict(dataset=name, n=len(x), d=x.shape[1], q=len(q), c=len(np.unique(y)), split=split,
                   row_digest=_signature(tr, te), archive=DIGESTS[task.code])
        print(name, len(x), len(q), x.shape[1], flush=True)
        rows.append(row)
    root = RESULTS / args.manifest
    root.mkdir(exist_ok=False)
    pd.DataFrame(rows).to_csv(root / "summary.csv", mode="x", index=False)
    with (root / "manifest.json").open("x") as fp:
        json.dump(dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), tasks=rows), fp, indent=2)


if __name__ == "__main__":
    main()
