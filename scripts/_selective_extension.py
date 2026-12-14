"""Read four long and two medium UCI tasks without model access.

    python scripts/_selective_extension.py --manifest extension_295

On A800 with tabicl, after uploading the verified archives collected by
fetch_selective_extension.ps1. Raw rows and labels stay in memory. The
manifest contains only source digests, dimensions and split fingerprints.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from _selective_uci import _signature
from eval_selective import RESULTS


# ---- New sources. Do not alter the earlier evaluation manifest or its reader.
SOURCE = Path(__file__).resolve().parents[1] / "_tmp_scripts/rars_external"
SPLIT_SEED = 20261213
DIGESTS = {
    117: "54fd206becffcfaf099544c3938c681d64a65709800c94c00a4fba0a00df10c9",
    227: "a24c26b532588da9b25c0939cd47d8918400c345679e71b02512e2623ebaa577",
    310: "893512b82dfd7a7c345d84195b1c8019fbca0fa0d7820ce491ce5aa45ec3782f",
    372: "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379",
    602: "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f",
    848: "722ccc235bdcb3316cf02f78d0389f2b0c8d2e32822b1a951dfa910ac82959a1",
}


@dataclass(frozen=True)
class Task:
    """An archive name, expected shape and optionally a predetermined boundary."""

    code: int
    rows: int
    features: int
    classes: int
    boundary: int = 0


TASKS = {
    "CensusIncomeKDD": Task(117, 299285, 40, 2, 199523),
    "Nomao": Task(227, 34465, 118, 2, 29104),
    "UJIIndoorLocFloor": Task(310, 21048, 520, 5, 19937),
    "HTRU2": Task(372, 17898, 8, 2),
    "DryBean": Task(602, 13611, 16, 7),
    "SecondaryMushroom": Task(848, 61069, 20, 2),
}


def _source(task: Task) -> Path:
    file = SOURCE / f"uci_{task.code}.zip"
    if hashlib.sha256(file.read_bytes()).hexdigest() != DIGESTS[task.code]:
        raise ValueError("UCI checksum mismatch")
    return file


def _xy(frame: pd.DataFrame, column: int | str, remove: tuple = ()) -> tuple[pd.DataFrame, np.ndarray]:
    outcome = frame.pop(column)
    if outcome.isna().any():
        raise ValueError("Missing class label")
    y = outcome.astype(str).str.strip().str.removesuffix(".").to_numpy(dtype=str)
    x = frame.drop(columns=list(remove)).copy()
    x.columns = [f"feature_{j}" for j in range(x.shape[1])]
    return x, y


def _floor(data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Use only the 520 signal columns, excluding all participant and location metadata."""
    expected = [f"WAP{i:03d}" for i in range(1, 521)]
    if list(data.columns[:520]) != expected:
        raise ValueError("Unexpected indoor-location schema")
    return _xy(data[expected + ["FLOOR"]].copy(), "FLOOR")


def _read(code: int, archive: ZipFile) -> list[tuple[pd.DataFrame, np.ndarray]]:
    if code == 117:
        inner = BytesIO(archive.read("census.tar.gz"))
        frames = []
        with tarfile.open(fileobj=inner, mode="r:gz") as t:
            for name in ("census-income.data", "census-income.test"):
                with t.extractfile(name) as file:
                    frame = pd.read_csv(file, header=None, skipinitialspace=True, low_memory=False, na_values=["?"])
                # The source names file gives the sampling weight at position 25.
                frames.append(_xy(frame, 41, (24,)))
        return frames
    if code == 227:
        frame = pd.read_csv(archive.open("Nomao/Nomao.data"), header=None, na_values=["?"], low_memory=False)
        return [_xy(frame, 119, (0,))]
    if code == 310:
        return [_floor(pd.read_csv(archive.open("UJIndoorLoc/" + key + "Data.csv"))) for key in ("training", "validation")]
    if code == 372:
        return [_xy(pd.read_csv(archive.open("HTRU_2.csv"), header=None), 8)]
    if code == 602:
        data = archive.read("DryBeanDataset/Dry_Bean_Dataset.arff").splitlines()
        index = next(i for i, line in enumerate(data) if line.strip().lower() == b"@data")
        return [_xy(pd.read_csv(BytesIO(b"\n".join(data[index + 1:])), header=None), 16)]
    if code == 848:
        inner = BytesIO(archive.read("MushroomDataset.zip"))
        with ZipFile(inner) as data:
            frame = pd.read_csv(data.open("MushroomDataset/secondary_data.csv"), sep=";")
        return [_xy(frame, "class")]
    raise ValueError("Unregistered task code")


# ---- Keep published file boundaries or the annotated labeling cohorts.
def _unique_split(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Keep identical feature vectors together without consulting their labels."""
    keys = pd.util.hash_pandas_object(x, index=False).to_numpy()
    if np.unique(keys).size != len(x.drop_duplicates()):
        raise ValueError("Ambiguous group digest")
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SPLIT_SEED)
    tr, te = next(splitter.split(x, groups=keys))
    if np.intersect1d(keys[tr], keys[te]).size:
        raise ValueError("A duplicate group was split")
    return tr, te


def _split(task: Task, frames: list[tuple[pd.DataFrame, np.ndarray]]) -> tuple:
    if (sum(len(y) for x, y in frames) != task.rows or len(frames) != 1 + int(task.code in (117, 310))
            or any(x.shape != (len(y), task.features) for x, y in frames)):
        raise ValueError("Raw UCI dimensions changed")
    if len(frames) == 2:
        (a, b), (q, r) = frames
        if len(b) != task.boundary or list(a.columns) != list(q.columns):
            raise ValueError("File split changed")
        tr, te = np.arange(len(b)), np.arange(len(b), task.rows)
        split = "files"
    else:
        x, y = frames[0]
        if task.code == 227:
            split = "human-prior-to-later"
            tr, te = np.arange(task.boundary), np.arange(task.boundary, task.rows)
        else:
            split = f"unique-{SPLIT_SEED}"
            tr, te = _unique_split(x)
        a, b, q, r = x.iloc[tr], y[tr], x.iloc[te], y[te]
    if (len(np.unique(b)) != task.classes or not np.array_equal(np.unique(b), np.unique(r))
            or not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(task.rows))):
        raise ValueError("Incomplete label coverage or row partition")
    return split, a, b, q, r, tr, te


def load_task(name: str) -> tuple:
    """Read the registered classification task with source integrity checks."""
    task = TASKS[name]
    with ZipFile(_source(task)) as z:
        return _split(task, _read(task.code, z))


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
