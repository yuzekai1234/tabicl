"""Data and fixed splits for the RARS regression study on A800-80G-8.

Use through run_rars_reference.py and compare_rars_regression.py.
Prediction and scoring have separate entry points. No predictor accepts
targets for the queries.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np
import pandas as pd


# ---- Fresh, private deployment. No results or code under the shared checkout.
BENCH = Path(os.environ.get("RARS_BENCH", "/data/yzk/tableicl/benchmark"))
TALENT = Path(os.environ.get("RARS_TALENT", "/data/yzk/tabicl_rars_reg_1213/data/talent/data"))
RESULTS = Path(os.environ.get("RARS_RESULTS", "/data/yzk/tableicl/rars_reg_1213"))
CHECKPOINT = Path(os.environ.get(
    "TABICL_CHECKPOINT_DIR", "/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245",
)) / "tabicl-regressor-v2-20260212.ckpt"
CHECKSUM = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
SEEDS = (17, 71, 209)
TARGET = "__target__"

# Prioritize varied validation problems, avoiding apparent TabArena relatives.
# These two lists never index TALENT test during method development.
TUNE = (
    "1000-Cameras-Dataset", "2dplanes", "3D_Estimation_using_RSSI_of_WLAN_dataset",
    "Abalone_reg", "Ailerons", "BNG(lowbwt)", "BNG(mv)", "Brazilian_houses_reproduced",
    "CPS1988", "Facebook_Comment_Volume", "Goodreads-Computer-Books",
    "Kaggle_bike_sharing_demand_challange", "Large-scale_Wave_Energy_Farm_Sydney_49",
    "Mobile_Phone_Market_in_Ghana", "NASA_PHM2008", "OnlineNewsPopularity",
    "Parkinsons_Telemonitoring", "Shop_Customer_Data", "avocado_sales", "bank32nh",
    "Bias_correction_r", "colleges", "combined_cycle_power_plant", "fried",
    "gas_turbine_CO_and_NOx_emission", "kin8nm", "pol_reg", "sensory",
    "steel_industry_energy_consumption", "topo_2_1",
)
CHECK = (
    "BNG(echoMonths)", "BNG(stock)", "CookbookReviews", "Data_Science_Salaries",
    "IEEE80211aa-GATS", "Job_Profitability", "Laptop_Prices_Dataset", "Moneyball",
    "NHANES_age_prediction", "Parkinson_Multiple_Sound_Recording", "SAT11-HAND-runtime-regression",
    "auction_verification", "dataset_sales", "fifa", "garments_worker_productivity",
    "housing_price_prediction", "puma8NH", "satellite_image", "space_ga", "sulfur",
)

# Small independent OpenML development tasks. Avoid obvious overlaps with
# TALENT (e.g., boston, crime, delta_elevators, cpu_act, cpu_small, wind).
DEV_IDS = (
    43878, 555, 456, 518, 551, 482, 196, 207, 512, 560, 695, 689, 210, 1051,
    534, 42360, 42362, 232, 4544, 1070, 567, 553, 42364, 566, 405, 511, 522,
    529, 660, 663, 40601, 42366, 42110, 206, 44056, 42368,
)


def seed_for(*keys: object) -> int:
    """Return the stable integer used by the classification harness."""
    return zlib.crc32("|".join(map(str, keys)).encode()) % (2**31)


def digest_ids(indices: np.ndarray) -> str:
    """Hash the exact ordered indices as little-endian signed int64."""
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def file_hash(path: Path) -> str:
    """Stream a SHA-256 checksum without holding the data in memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


# ---- Keep evaluation labels out of all method signatures
@dataclass(frozen=True)
class Table:
    """The entire information available for one prediction problem."""

    x: pd.DataFrame
    y: np.ndarray
    query: pd.DataFrame

    def __post_init__(self) -> None:
        if (len(self.x) != len(self.y) or len(self.y) < 4 or not len(self.query)
                or self.y.ndim != 1 or not np.isfinite(self.y).all()
                or not self.query.columns.equals(self.x.columns) or TARGET in self.x):
            raise ValueError("Invalid training table or query schema")


@dataclass(frozen=True)
class Task:
    """Immutable description of one split. No method is chosen by dataset name."""

    suite: str
    name: str
    split: str
    size: int
    did: int = 0

    @property
    def key(self) -> str:
        """Return a collision-resistant, file-safe run key."""
        return hashlib.sha256(json.dumps((self.suite, self.name, self.split)).encode()).hexdigest()[:24]


def tasks(suite: str, repeats: int = 10) -> list[Task]:
    """Enumerate complete official suites or disjoint development groups."""
    if not 1 <= repeats <= 10:
        raise ValueError("Require 1 to 10 repeats")
    items = []
    if suite == "tabarena":
        meta = pd.read_csv(BENCH / "splits/tabarena_reg.csv")
        if len(meta) != 13 or meta.did.nunique() != 13:
            raise ValueError("Expected the 13 TabArena-v0.1 regression tables")
        for r in meta.itertuples():
            for repeat in range(repeats):
                for fold in range(3):
                    items.append(Task(suite, r.name, f"r{repeat}f{fold}", r.NumberOfInstances, r.did))
    elif suite in ("tune", "check", "talent"):
        for path in sorted(TALENT.glob("*/info.json")):
            info = json.loads(path.read_text())
            name = path.parent.name
            if info["task_type"] != "regression":
                continue
            if (suite == "tune" and name not in TUNE) or (suite == "check" and name not in CHECK):
                continue
            items.append(Task(suite, name, "test" if suite == "talent" else "val", info["train_size"]))
        if len(items) != {"tune": len(TUNE), "check": len(CHECK), "talent": 100}[suite]:
            raise ValueError("Wrong TALENT release, use dataset-250115.zip")
    elif suite == "dev":
        meta = pd.read_csv(BENCH / "splits/val_reg.csv")
        for r in meta.itertuples():
            if r.openml_did in DEV_IDS:
                items.append(Task(suite, r.name, "dev", r.n_samples, r.openml_did))
        if len(items) != len(DEV_IDS):
            raise ValueError("Missing OpenML development problems")
    else:
        raise ValueError(suite)
    return sorted(items, key=lambda r: (-r.size, r.split, r.name))


def _features(folder: Path, part: str) -> pd.DataFrame:
    parts = []
    for kind in ("N", "C"):
        path = folder / f"{kind}_{part}.npy"
        if not path.is_file():
            continue
        raw = np.load(path, allow_pickle=True)
        if kind == "N":
            frame = pd.DataFrame(raw.astype(float))
        else:
            frame = pd.DataFrame(raw).astype(str).astype("category")
        parts.append(frame.add_prefix(kind))
    return pd.concat(parts, axis=1)


def _labels(path: Path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=True), dtype=np.float64).reshape(-1)


def _arena_indices(task: Task, n: int) -> tuple[np.ndarray, np.ndarray]:
    path = BENCH / "tabarena" / f"{task.did}_{task.name}_splits.json"
    data = json.loads(path.read_text())
    if data["did"] != task.did or data["n_repeats"] != 10 or data["n_folds"] != 3:
        raise ValueError("Unexpected official split")
    part, = [r for r in data["splits"] if f"r{r['repeat']}f{r['fold']}" == task.split]
    tr, te = np.array(part["train"]), np.array(part["test"])
    if not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(n)):
        raise ValueError("Train/test must partition the table without overlap")
    return tr, te


def inputs(task: Task) -> tuple[Table, str]:
    """Load predictors and support labels. Never index the query labels."""
    if task.suite in ("talent", "tune", "check"):
        folder = TALENT / task.name
        if task.split != ("test" if task.suite == "talent" else "val"):
            raise ValueError("Unexpected fold")
        x, query = _features(folder, "train"), _features(folder, task.split)
        y = _labels(folder / "y_train.npy")
        tr = np.arange(len(y))
        te = np.arange(len(tr), len(tr) + len(query))
        info = json.loads((folder / "info.json").read_text())
        if len(y) != info["train_size"] or len(query) != info[f"{task.split}_size"]:
            raise ValueError("Unexpected partition sizes")
    else:
        if task.suite == "tabarena":
            path = BENCH / "tabarena" / f"{task.did}_{task.name}.parquet"
            tr, te = _arena_indices(task, task.size)
        elif task.suite == "dev":
            path, = (BENCH / "val_tabpfn_reg").glob(f"{task.did}_*.parquet")
            ids = np.random.default_rng(seed_for(task.name, "dev")).permutation(task.size)
            tr, te = np.split(ids, [round(task.size * 2 / 3)])
        else:
            raise ValueError(task.suite)
        frame = pd.read_parquet(path)
        if len(frame) != task.size:
            raise ValueError("Mismatched OpenML size")
        target = frame.pop(TARGET).to_numpy(dtype=np.float64)
        x, query = frame.iloc[tr], frame.iloc[te]
        y = target[tr]
    table = Table(x.reset_index(drop=True), y, query.reset_index(drop=True))
    digest = hashlib.sha256((task.key + digest_ids(tr) + digest_ids(te)).encode())
    for data in (table.x, table.query):
        digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy(dtype="<u8").tobytes())
    digest.update(np.asarray(y, dtype="<f8").tobytes())
    return table, digest.hexdigest()


def outcomes(task: Task) -> np.ndarray:
    """Read the matching query labels only at scoring time."""
    if task.suite in ("talent", "tune", "check"):
        if task.split != ("test" if task.suite == "talent" else "val"):
            raise ValueError("Unexpected fold")
        truth = _labels(TALENT / task.name / f"y_{task.split}.npy")
    else:
        if task.suite == "tabarena":
            path = BENCH / "tabarena" / f"{task.did}_{task.name}.parquet"
            _, test = _arena_indices(task, task.size)
        elif task.suite == "dev":
            path, = (BENCH / "val_tabpfn_reg").glob(f"{task.did}_*.parquet")
            ids = np.random.default_rng(seed_for(task.name, "dev")).permutation(task.size)
            test = ids[round(task.size * 2 / 3):]
        else:
            raise ValueError(task.suite)
        truth = pd.read_parquet(path, columns=[TARGET])[TARGET].to_numpy(dtype=np.float64)[test]
    if not np.isfinite(truth).all():
        raise ValueError("Invalid outer labels")
    return truth


def load(task: Task) -> tuple[Table, str, np.ndarray]:
    """Load one development split. Do not expose test outcomes via this helper."""
    if task.suite not in ("tune", "dev", "check"):
        raise ValueError("Use inputs and the independent scorer for test splits")
    table, key = inputs(task)
    truth = outcomes(task)
    if len(truth) != len(table.query):
        raise ValueError("Mismatched query length")
    return table, key, truth


def score(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Evaluate on the original target scale after all predictions are fixed."""
    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    err = pred - truth
    mse = np.mean(err**2)
    var = truth.var()
    r2 = 1 - mse / var if var else float(mse == 0)
    return dict(rmse=float(np.sqrt(mse)), mae=float(np.abs(err).mean()), r2=float(r2))
