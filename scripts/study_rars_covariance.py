"""Reconstruct the omitted-row ExtraTrees response field on the training panels.

    python scripts/study_rars_covariance.py --kind class --draws 1 2 3
    python scripts/study_rars_covariance.py --kind regression

CPU-only extraction on A800. No new predictor enters the endpoints. A replay
checks the mean of the individual trees against the pre-existing forest observation.
Keep the resulting private caches on the server next to the original evidence.
"""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import torch
from torch import Tensor

from _rars_lab import RUNS
from _rars_reg_data import Table, Task, inputs
from _rars_reg_sources import _features
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection


BANK = ROOT / "ucov_bank"
SIGN_SEED = 7407
DISCRETE = 64
REAL = 96


# ---- Only U ever enters the individual trees. Their means reproduce archived measurements.
def _contrast(width: int, classes: int) -> np.ndarray:
    if classes < 2:
        raise ValueError("Require at least two known classes")
    if classes == 2:
        return np.tile(np.array([1., -1.])/sqrt(2.), (width, 1))
    return np.random.default_rng(SIGN_SEED).choice([-1., 1.], size=(width, classes))


def votes(
    x: np.ndarray, y: np.ndarray, dest: np.ndarray, c: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project each tree once, with the original column dictionary including missing classes."""
    model = ExtraTreesClassifier(n_estimators=DISCRETE, n_jobs=1, random_state=123, max_depth=24, max_features="sqrt")
    model.fit(x, y)
    signs = _contrast(DISCRETE, c)
    active = np.asarray(model.classes_, dtype=np.int64)
    mean = np.zeros((len(dest), c))
    coordinates = np.empty((len(dest), DISCRETE))
    for j, tree in enumerate(model.estimators_):
        p = tree.predict_proba(dest)
        mean[:, active] += p
        coordinates[:, j] = p @ signs[j, active]
    mean /= DISCRETE
    coordinates -= mean @ signs.T
    return mean, coordinates/sqrt(DISCRETE-1)


def responses(
    table: Table, ids: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and centered coordinates in the original target units."""
    u = np.setdiff1d(np.arange(len(table.y)), ids)
    x, dest, _ = _features(table, u, ids)
    center, scale = table.y[u].mean(), table.y[u].std() or 1.
    y = ((table.y[u]-center)/scale).astype(np.float32)
    if np.ptp(y) == 0. or not np.ptp(x, axis=0).any():
        return np.full(len(dest), y.mean()*scale+center), np.zeros((len(dest), REAL))
    model = ExtraTreesRegressor(n_estimators=REAL, max_features=min(40, x.shape[1]), random_state=seed, n_jobs=1)
    model.fit(x, y)
    matrix = np.empty((len(dest), REAL))
    mean = np.zeros(len(dest))
    for j, tree in enumerate(model.estimators_):
        matrix[:, j] = tree.predict(dest)
        mean += matrix[:, j]
    mean /= REAL
    return mean*scale+center, (matrix-mean[:, None])*scale/sqrt(REAL-1)


def _class_key(panel: str, i: int) -> Path:
    if panel not in {f"{p}{j}" for p in ("bins", "repbin") for j in (1, 2, 3)} or i not in range(238):
        raise ValueError("Only internal classification panels are allowed")
    return BANK / panel / f"{i}.pt"


def _prepare_class(panel: str, i: int) -> tuple[dict, float]:
    data = torch.load(RUNS / panel / f"{i}.pt", map_location="cpu", weights_only=True)
    meta, x, labels, ids = (data[k] for k in ("meta", "x", "labels", "ids"))
    source_name = ("population" if panel.startswith("bins") else "reppop")+panel[-1]
    old = torch.load(RUNS / source_name / f"{i}.pt", map_location="cpu", weights_only=True)
    if any(meta[k] != old[k] for k in ("key", "assigned")):
        raise ValueError("Different internal input or support")
    source = torch.ones_like(labels, dtype=torch.bool)
    source[ids] = False
    dest = torch.cat([x[ids], data["query"]]).float().numpy()
    m, d = votes(x[source].float().numpy(), labels[source].numpy(), dest, meta["c"])
    z = torch.from_numpy(np.log(m+.002/meta["c"])).float()
    error = (z-z.mean(1, keepdim=True)-old["a"]["T"][:, :, 1]).abs().max().item()
    if error > 5.e-6:
        raise ValueError(("Discrete forest is not reproduced", error))
    info = dict(key=meta["key"], assigned=meta["assigned"], ids=ids, trial=meta["trial"],
                m=torch.from_numpy(m), d=torch.from_numpy(d).float(), log=z)
    return info, error


def _prepare_real(task: Task, trial: int) -> tuple[dict, float]:
    if task.suite not in ("dev", "tune"):
        raise ValueError("Not a development task")
    table, key = inputs(task)
    ids, _, basis, _ = recover(table, key, task, trial, "cpu")
    other, seed = selection(table, task, trial)
    if not np.array_equal(ids, other):
        raise ValueError("Wrong active rows")
    m, d = responses(table, ids, seed)
    value = torch.from_numpy(m)
    torch.testing.assert_close(value, basis[:, -1], rtol=1.e-12, atol=1.e-10)
    return dict(key=key, ids=torch.from_numpy(ids), trial=trial, m=value,
                d=torch.from_numpy(d).float()), (value-basis[:, -1]).abs().max().item()


# ---- Bind every additional coordinate to the original split and ordered receivers
def get_class(panel: str, i: int, meta: dict, ids: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
    """Recover the original forest log probabilities including their GPU centering."""
    data = torch.load(_class_key(panel, i), map_location=ids.device, weights_only=True)
    z = data["log"]
    if (any(data[k] != meta[k] for k in ("key", "assigned", "trial")) or not torch.equal(data["ids"], ids)
            or not torch.equal(z-z.mean(1, keepdim=True), active)):
        raise ValueError("Forest response and original probabilities are not paired")
    return data["m"].float(), data["d"]


def get_real(task: Task, trial: int, key: str, ids: np.ndarray, basis: Tensor) -> tuple[Tensor, Tensor]:
    """Return unstandardized continuous responses, preserving the official unit convention."""
    if task.suite not in ("dev", "tune"):
        raise ValueError("Not a development task")
    data = torch.load(result_path(BANK, task, trial), map_location=basis.device, weights_only=True)
    if (data["key"] != key or data["trial"] != trial
            or not torch.equal(data["ids"], torch.as_tensor(ids, device=basis.device))):
        raise ValueError("Changed continuous split or ordering")
    torch.testing.assert_close(data["m"], basis[:, -1], rtol=1.e-12, atol=1.e-10)
    return data["m"][:, None], data["d"]


def main() -> None:
    """Prepare an explicitly bounded set of classification or regression development draws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("class", "regression"), required=True)
    parser.add_argument("--draws", nargs="+", type=int, choices=range(1, 7), default=[1, 2, 3])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.kind == "class":
        jobs = [((f"bins{d}" if d <= 3 else f"repbin{d-3}"), i) for d in args.draws for i in range(238)]
    else:
        jobs = schedule(["internal"])
    for i, (group, j) in enumerate(jobs[:args.limit]):
        start = time.monotonic()
        real = args.kind == "regression"
        path = result_path(BANK, group, j) if real else _class_key(group, j)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        data, error = _prepare_real(group, j) if real else _prepare_class(group, j)
        if not torch.isfinite(data["d"]).all():
            raise ValueError("Nonfinite responses")
        atomic(data, path)
        print(args.kind, i, path.name, error, round(time.monotonic()-start, 2), flush=True)
    print("verified", args.kind, len(jobs[:args.limit]), flush=True)


if __name__ == "__main__":
    main()
