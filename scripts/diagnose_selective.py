"""Inspect per-class errors and prevalence shifts in local ICL predictions.

Run with the validation labels of the eight long development tasks only.
No test score is loaded. The score columns use original class order.
    GPUS=0,1,2,3,4,5,6,7 bash scripts/diagnose_selective.sh a61_class \
        --profiles 2/100 4/75 4/100 --sample_seeds 17 71 209 --max_test 0
Only quality is comparable here. All routes reuse identical expert predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import iter_tables
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._partition import Partition, route_mass


# ---- Matched probability readouts
def _mixtures(
    logits: Tensor,
    mass: Tensor,
    all_counts: Tensor,
    local_counts: Tensor,
    temperature: float,
) -> dict[str, Tensor]:
    """Return distribution mixtures for the same query and the same G contexts."""
    if (logits.ndim != 3 or logits.shape[:2] != mass.shape or logits.shape[1:] != local_counts.shape
            or all_counts.shape != logits.shape[2:] or temperature <= 0):
        raise ValueError("Mismatched local posteriors")
    scores = logits.float() / temperature
    p = scores.softmax(2)
    excess = (local_counts + 1) / (local_counts.sum(1, keepdim=True) + logits.size(2))
    base = (all_counts + 1) / (all_counts.sum() + logits.size(2))
    ratio = excess.log() - base.log()
    shifted = (scores - 0.5 * ratio).softmax(2)
    out = {}
    for rule in (("soft", "hard") if mass.size(1) == 2 else ("soft", "top2", "hard")):
        w = route_mass(mass, rule).unsqueeze(-1)
        raw = (w * scores).sum(1)
        out[rule] = raw.softmax(1)
        out[rule + "_prob"] = (w * p).sum(1)
        out[rule + "_prior"] = (raw - 0.5 * (w * ratio).sum(1)).softmax(1)
        out[rule + "_both"] = (w * shifted).sum(1)
    return out


def _summary(
    targets: np.ndarray,
    probabilities: np.ndarray,
    train: np.ndarray,
    local: np.ndarray,
    mass: np.ndarray,
) -> list[dict]:
    """Report rates, per-class one-vs-rest AUC and conditional true-label loss."""
    n_classes = probabilities.shape[1]
    if (not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=3e-6)
            or (targets < 0).any() or (targets >= n_classes).any()):
        raise ValueError("Invalid probability or class order")
    local_rate = local / local.sum(1, keepdims=True)
    out = []
    for c in range(n_classes):
        which = targets == c
        true_p = probabilities[which, c]
        scores = probabilities[:, c]
        out.append(dict(
            class_id=c, support=int(train[c]), observations=int(which.sum()), support_rate=train[c] / train.sum(),
            query_rate=which.mean(), min_rate=local_rate[:, c].min(), max_rate=local_rate[:, c].max(),
            routed_rate=(mass[which] @ local_rate[:, c]).mean() if which.any() else None,
            mean_probability=scores.mean(), mean_true_probability=true_p.mean() if which.any() else None,
            auc_ovr=roc_auc_score(which, scores) if which.any() and not which.all() else None,
            true_loss=-np.log(true_p.clip(1e-15, 1)).mean() if which.any() else None,
        ))
    return out


# ---- Read-only inference on the long development split
@torch.no_grad()
def _diagnose(args: argparse.Namespace, batch: tuple):
    name, split, xtr, ytr, xte, yte = batch
    print(name, split, f"{len(ytr)}+{len(yte)}", flush=True)
    clf = TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, n_estimators=1, device="cuda:0",
        random_state=args.seed, use_amp=False, use_fa3=False,
    ).fit(xtr, ytr)
    test = np.searchsorted(clf.classes_, yte)
    if not np.isin(yte, clf.classes_).all():
        raise ValueError("This diagnostic requires known labels")
    g = clf.ensemble_generator_
    views = g.transform(clf.X_encoder_.transform(xte), mode="both")
    (key, (xs, ys)), = views.items()
    shuffle = np.asarray(g.class_shuffles_[key][0])
    x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
    y = torch.as_tensor(ys[0], device=clf.device_, dtype=torch.float32)
    n, c = len(y), clf.n_classes_
    train = torch.bincount(y.long(), minlength=c)
    counts = train.cpu().numpy()[shuffle]
    if not np.array_equal(counts, np.unique(ytr, return_counts=True)[1]):
        raise ValueError("Class shuffling changed the label distribution")
    dense = clf.predict_proba(xte)
    info = dict(dataset=name, split=split, n=n, q=len(yte), classes=c)
    yield info | dict(profile="full", seed=-1, method="dense", k=n, contexts=1), dense, counts, counts[None], \
        np.ones((len(yte), 1)), test
    for seed in args.sample_seeds:
        for profile in args.profiles:
            groups, percent = map(int, profile.split("/"))
            k = math.ceil(n * percent / (groups * 100))
            layout = Partition.fit(x[:n], y, c, groups, k, bench._seed(name, split, seed), "cover")
            pred = layout.candidates(clf.model_, x, y, clf.inference_config_, c)
            mass = layout.layout.weights(x[n:])
            local = torch.stack([torch.bincount(y[i].long(), minlength=c) for i in layout.ids])
            data = info | dict(profile=profile, seed=seed, k=k, contexts=groups)
            for method, p in _mixtures(pred, mass, train, local, clf.softmax_temperature).items():
                weights = route_mass(mass, method.split("_")[0])
                yield data | dict(method=method), p.cpu().numpy()[:, shuffle], counts, \
                    local.cpu().numpy()[:, shuffle], weights.cpu().numpy(), test
            print(name, profile, seed, flush=True)


# ---- Shard entry
def main() -> None:
    """Restrict the experiment to TALENT training and validation from longdev."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--profiles", nargs="+", default=["2/100", "4/75", "4/100"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[17, 71, 209])
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--max_test", type=int, default=2048)
    p.add_argument("--datasets", default="")
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not 0 <= args.shard < args.shards
            or any(not re.fullmatch(r"(2|4|8)/(50|75|90|100|110|125|150)", s) for s in args.profiles)
            or min(args.max_train, args.max_test) < 0 or len(set(args.profiles)) != len(args.profiles)
            or len(set(args.sample_seeds)) != len(args.sample_seeds)):
        p.error("Invalid name, shard, profile, sample cap or seed")
    args.suite, args.max_features, args.min_train = "longdev", 0, 16384
    args.max_test = args.max_test or None
    args.max_train = args.max_train or None
    root = RESULTS / args.name
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"classes_{args.shard:02d}.csv"
    meta = dict(args=vars(args), model=hashlib.sha256(OFFICIAL.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with target.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, indent=2)
    columns = ["dataset", "split", "n", "q", "classes", "profile", "seed", "method", "contexts", "k",
               "class_id", "support", "observations", "support_rate", "query_rate", "min_rate", "max_rate",
               "routed_rate", "mean_probability", "mean_true_probability", "auc_ovr", "true_loss",
               "auc", "acc", "logloss"]
    with target.open("x", newline="") as fp, warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for batch in iter_tables(args):
            for meta, prob, train, local, weights, test in _diagnose(args, batch):
                labels = np.arange(len(train))
                metrics = bench.metrics(test, labels, prob, labels)
                for detail in _summary(test, prob, train, local, weights):
                    writer.writerow(dict(**meta, **metrics, **detail))
                fp.flush()
    print(f"DONE shard={args.shard}")


if __name__ == "__main__":
    main()
