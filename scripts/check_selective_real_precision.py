"""Isolate mixed-precision sensitivity in a compact support encoder on A800.

Usage in tabicl:
    bash scripts/check_selective_real_precision.sh a41_precision --seeds 17
    bash scripts/check_selective_real_precision.sh a41_replicate --seeds 71 209 312 873 \
        --datasets Click_prediction_small,Cardiovascular-Disease-dataset

Use the same fitted estimator, row IDs and views for all eight precision
policies. Shard the Cartesian product of tables and sample seeds. A policy
consists of three bits for column, row and ICL autocast, respectively.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import traceback
import warnings

import numpy as np
import torch

import eval_clf as bench
from _selective_splits import LONGDEV, iter_tables
from eval_selective import OFFICIAL, RESULTS
from tabicl.selective import SelectiveClassifier


# ---- Independent estimator on one table
def _trial(name: str, seed: int, args: argparse.Namespace, writer: csv.DictWriter) -> None:
    local = argparse.Namespace(**vars(args))
    local.datasets = name
    local.shard, local.shards = 0, 1
    local.suite, local.min_train, local.max_features = "longdev", args.k + 1, 0
    ((_, split, xtr, ytr, xte, yte),) = iter_tables(local)
    classes = np.unique(np.concatenate((ytr, yte)))
    clf = SelectiveClassifier(
        model_path=OFFICIAL, active_rows=args.k, memory="features", pool=True, sampling="cycle",
        n_estimators=args.views, device="cuda", random_state=42, sample_seed=bench._seed(name, split, seed),
        use_amp=False, cache=False,
    ).fit(xtr, ytr)
    cfg = clf.engine_.inference_config_
    base = dict(dataset=name, seed=seed, k=args.k, n=len(ytr), d=xtr.shape[1], q=len(yte))
    ref = None
    for bits in itertools.product((0, 1), repeat=3):
        policy = "p" + "".join(map(str, bits))
        try:
            cfg.update_from_dict({
                key: dict(use_amp=bool(on))
                for key, on in zip(("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG"), bits)
            })
            proba = clf.predict_proba(xte)
            if not np.isfinite(proba).all():
                raise ValueError("Nonfinite probability")
            if bits == (0, 0, 0):
                ref = proba
            if ref is None:
                raise RuntimeError("No FP32 reference")
            scores = bench.metrics(yte, clf.classes_, proba, classes)
            diff = np.abs(ref - proba)
            writer.writerow(dict(**base, policy=policy, **scores, max_abs=diff.max(), mean_abs=diff.mean()))
            print(name, seed, policy, scores, flush=True)
        except Exception as exc:
            traceback.print_exc()
            writer.writerow(dict(**base, policy=policy, error=f"{type(exc).__name__}: {exc}"[:250]))
            torch.cuda.empty_cache()


# ---- Per-shard outputs
def main() -> None:
    """Write one immutable CSV per rank and report any failed policy explicitly."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--datasets", default=",".join(LONGDEV))
    p.add_argument("--seeds", nargs="+", type=int, default=[17])
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--k", type=int, default=8192)
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--max_test", type=int, default=2048)
    args = p.parse_args()
    names = args.datasets.split(",")
    if (not args.name.replace("_", "").isalnum() or not set(names) <= set(LONGDEV)
            or len(set(names)) != len(names) or len(set(args.seeds)) != len(args.seeds)
            or min(args.k, args.max_train, args.max_test, args.views) < 1 or args.k >= args.max_train):
        p.error("Invalid experiment definition")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=True, parents=True)
    path = dst / f"precision_{rank:02d}.csv"
    with path.with_suffix(".json").open("x") as fp:
        json.dump(dict(args=vars(args), sha256=hashlib.sha256(OFFICIAL.read_bytes()).hexdigest(),
                       torch=torch.__version__, gpu=torch.cuda.get_device_name()), fp, indent=2)
    fields = ["dataset", "seed", "n", "d", "q", "k", "policy", "auc", "logloss", "acc", "mean_abs", "max_abs", "error"]
    with path.open("x", newline="") as fp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for i, (name, seed) in enumerate(itertools.product(names, args.seeds)):
            if i % world == rank:
                _trial(name, seed, args, writer)
                fp.flush()
    print("DONE", rank, flush=True)


if __name__ == "__main__":
    main()
