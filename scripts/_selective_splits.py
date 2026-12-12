"""Paired benchmark inputs for scripts/eval_selective.py and systems measurements."""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import numpy as np
import pandas as pd

import eval_clf as bench


# ---- Independent long-context development split; see docs/selective_protocol.md
LONGDEV = (
    "CDC_Diabetes_Health_Indicators",
    "Cardiovascular-Disease-dataset",
    "Click_prediction_small",
    "INNHotelsGroup",
    "Rain_in_Australia",
    "electricity",
    "shuttle",
    "volkert",
)
SUITES = (*bench.SUITES, "longdev")


def iter_tables(args: argparse.Namespace) -> Iterator[tuple]:
    """Yield assigned TALENT tables early to avoid loading the same large arrays on every GPU.

    For val and TabArena retain the project's exact readers and split assignment.
    For TALENT, reserve the longdev tasks and never use their test partitions.
    """
    if args.suite not in ("longdev", "talent"):
        yield from bench.SUITES[args.suite](args)
        return
    is_dev = args.suite == "longdev"
    if is_dev:
        names = list(LONGDEV)
    else:
        folders = pd.read_csv(f"{bench.BENCH}/splits/talent_clf.csv").folder
        names = [f for f in folders if f not in LONGDEV]
    if args.datasets:
        names = [n for n in names if n in args.datasets.split(",")]
    for name in names[args.shard::args.shards]:
        xtr, ytr = bench._load_talent(name, "train")
        if len(ytr) < args.min_train or (args.max_features and xtr.shape[1] > args.max_features):
            continue
        xte, yte = bench._load_talent(name, "val" if is_dev else "test")
        seed = bench._seed(name, 0)
        tr = bench._subsample(np.arange(len(ytr)), ytr, args.max_train, seed)
        te = bench._subsample(np.arange(len(yte)), yte, args.max_test, seed + 1)
        yield name, 0, xtr.iloc[tr], ytr[tr], xte.iloc[te], yte[te]
