"""Diagnose class-conditional selection bias at small K on training supports.

    CUDA_VISIBLE_DEVICES=0 python scripts/diagnose_selective_bias.py --name a87_bias

No validation or test rows are opened. Compare selected class means with the
original full means. A negative centered cosine implies reversed feature-label
association in this linear statistic. Also compare true-class fractions of
support neighborhoods, with the probe itself removed. This is a descriptive
test of the selection mechanism, not a held-out estimate of accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import LONGDEV
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._active import cyclic_indices
from tabicl._model._metric import MetricMemory
from tabicl._model._routed_search import nearest_keys, score_cells
from tabicl._model._support_value import _contest, row_value


# ---- Fixed same-label quotas
def _support(name: str) -> tuple[Tensor, Tensor]:
    xtr, ytr = bench._load_talent(name, "train")
    clf = TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, n_estimators=1,
        device="cuda:0", use_amp=True, use_fa3=False, random_state=42,
    ).fit(xtr, ytr)
    (xs, ys), = clf.ensemble_generator_.transform(X=None, mode="train").values()
    x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
    y = torch.as_tensor(ys[0], device=clf.device_, dtype=torch.long)
    return MetricMemory.fit(x, y, clf.n_classes_, 42, steps=0).bank, y


def _means(bank: Tensor, y: Tensor, classes: int) -> Tensor:
    mass = torch.nn.functional.one_hot(y, classes).float()
    centers = (mass.T @ bank) / mass.sum(0).clamp_min(1)[:, None]
    return (centers - bank.mean(0)) * mass.mean(0).sqrt()[:, None]


def _choices(
    y: Tensor, value: Tensor, picked: Tensor, seed: int,
) -> dict[str, Tensor]:
    gen = torch.Generator(device=y.device).manual_seed(seed + 721)
    scores = torch.rand(len(y), generator=gen, device=y.device)
    priority = _contest(y, picked, value, seed + 17)
    controls = dict(sample=picked, impact=priority)
    # A randomized mixture within each deletion/retention contest avoids
    # always selecting the most extreme score of eight at 1/8 budget.
    controls["blend"] = _contest(y, picked, value, seed + 17, priority=.25)
    controls["low"] = _contest(y, picked, -value, seed + 17)
    controls["random"] = _contest(y, picked, scores, seed + 17)
    return controls


@torch.no_grad()
def _audit(name: str, args: argparse.Namespace) -> list[dict]:
    z, y = _support(name)
    n, classes = len(y), int(y.max()) + 1
    center = _means(z, y, classes)
    full_norm = center.norm().clamp_min(1e-6)
    records = []
    for trial in args.trials:
        seed = bench._seed(name, 0, trial)
        gen = torch.Generator(device=y.device).manual_seed(seed + 199)
        rows = torch.randperm(n, generator=gen, device=y.device)[:16384]
        near = nearest_keys(z, z[rows], 32, score_cells(z), exclude=rows)
        purity = (y[near] == y[rows, None]).float().mean(1)
        value = row_value(z, y, classes, "value", seed)
        for factor in (2, 4, 8):
            k = math.ceil(n / factor)
            sample = cyclic_indices(y, k, seed, 0)
            for rule, ids in _choices(y, value, sample, seed).items():
                if len(ids) != k or ids.unique().numel() != k or not torch.equal(
                    torch.bincount(y[sample]), torch.bincount(y[ids])
                ):
                    raise ValueError("Selection violated the class or size constraint")
                chosen = _means(z[ids], y[ids], classes)
                dot = (chosen * center).sum()
                membership = torch.zeros(n, device=y.device, dtype=torch.bool)
                membership[ids] = True
                mask = membership[rows]
                records.append(dict(
                    dataset=name, trial=trial, profile=f"1/{factor}", selector=rule, n=n, k=k,
                    indices=hashlib.sha256(np.asarray(ids.cpu(), dtype="<i8").tobytes()).hexdigest(),
                    cosine=float(dot / (full_norm * chosen.norm().clamp_min(1e-6))),
                    projection=float(dot / full_norm.square()),
                    offset=float((chosen - center).norm() / full_norm),
                    purity=float(purity.mean()), selected=float(purity[mask].mean()),
                    omitted=float(purity[~mask].mean()), represented=int(mask.sum()),
                    high_purity=float((purity[mask] >= .9).float().mean()),
                    conflict=float((purity[mask] < .25).float().mean()),
                    value_share=float(value[ids].sum() / value.sum().clamp_min(1e-8)),
                ))
    print(name, len(records), flush=True)
    return records


# ---- Report paired diagnostics
def main() -> None:
    """Only aggregate complete sets of trial-by-table comparisons."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--trials", nargs="+", type=int, default=[17, 71, 209])
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or len(set(args.trials)) != len(args.trials):
        p.error("Invalid diagnostic name or seed list")
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=False)
    records = pd.DataFrame([r for name in LONGDEV for r in _audit(name, args)])
    keys = ["profile", "selector"]
    if (len(records) != len(LONGDEV) * len(args.trials) * 3 * 5
            or not np.isfinite(records.select_dtypes("number")).all().all()
            or records.duplicated([*keys, "dataset", "trial"]).any()):
        raise ValueError("Incomplete grid")
    tables = records.groupby([*keys, "dataset"], as_index=False).mean(numeric_only=True)
    summary = tables.groupby(keys, as_index=False).mean(numeric_only=True)
    for tag, data in (("pairs", records), ("tables", tables), ("summary", summary)):
        data.to_csv(dst / (tag + ".csv"), mode="x", index=False)
    print("DONE", len(records))


if __name__ == "__main__":
    main()
