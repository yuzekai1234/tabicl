"""Estimate the incremental value of labels outside the deep contexts.

Example on A800, independent development tables only:
    RUNNER=study_selective_evidence GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a81_labels
    python scripts/study_selective.py --name a81_labels --summary st81_labels

A shared full-table search and reused Transformer logits make this an accuracy
ablation only. All corrected logits use the same temperature as the reference.
The full-view controls have the same label evidence, when applicable.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import itertools
import math
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch import Tensor

import eval_clf as bench
from study_selective import OFFICIAL, _evaluate, _layout
from tabicl import TabICLClassifier
from tabicl._model._metric import MetricMemory
from tabicl._model._partition import route_mass
from tabicl._model._routed_evidence import Visibility
from tabicl._model._routed_search import nearest_keys
from tabicl._model._tiled_context import tiled_logits


# ---- Shared logits and shallow evidence
CASES = {
    "add": [0.25, 1.],
    "omitted": [1., 4.],
    "unseen": [1., 4.],
    "log": [.05, .2],
    "dropped_log": [.2, .5],
    "unseen_log": [.2, .5],
    "pool": [.05, .15],
}
DENSE = ("pool", "log", "add")


def _strategies() -> list[str]:
    controls = [f"dense_{rule}_{v:g}" for rule in DENSE for v in CASES[rule]]
    return ["unchanged", *controls, *(f"{rule}_{v:g}" for rule in CASES for v in CASES[rule])]


def _methods(
    scores: Tensor,
    dense: Tensor,
    votes: Visibility,
) -> Iterator[tuple[str, Tensor]]:
    yield "unchanged", scores
    for rule in DENSE:
        for strength in CASES[rule]:
            yield f"dense_{rule}_{strength:g}", votes.correction(dense, rule, strength)
    for rule, strengths in CASES.items():
        for strength in strengths:
            yield f"{rule}_{strength:g}", votes.correction(scores, rule, strength)


def _features(batch: tuple, seed: int, amp: bool) -> tuple:
    """Fit one view of the entire table before masking deep slots."""
    _, _, xtr, ytr, xte = batch
    clf = TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, n_estimators=1, device="cuda:0",
        random_state=seed, use_amp=amp, use_fa3=False,
    ).fit(xtr, ytr)
    g = clf.ensemble_generator_
    views = g.transform(clf.X_encoder_.transform(xte), mode="both")
    (key, (xs, ys)), = views.items()
    order = np.asarray(g.class_shuffles_[key][0])
    x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
    y = torch.as_tensor(ys[0], device=clf.device_, dtype=torch.float32)
    return clf, x, y, order


def _predict(clf: TabICLClassifier, x: Tensor, y: Tensor, precision: str) -> Tensor:
    raw = tiled_logits(clf.model_, x[None], y[None], clf.inference_config_, clf.n_classes_, precision)
    return raw[0].float() / clf.softmax_temperature


def _base(batch: tuple, c: int) -> dict:
    name, split, xtr, ytr, xte = batch
    return dict(dataset=name, split=split, n=len(ytr), d=xtr.shape[1], q=len(xte), classes=c)


def _meta(base: dict) -> dict:
    return base | dict(strategy="dense", policy="dense", groups=1, k=base["n"], trial=-1, profile="full",
                       coverage=1., fraction=1., route_max=1., visits=1., shift=0.)


def _stats(base: dict, trial: int, profile: str, ids: Tensor, y: Tensor, mass: Tensor) -> dict:
    n, c = len(y), base["classes"]
    g, k = ids.shape
    overall = torch.bincount(y.long(), minlength=c) / n
    counts = torch.stack([torch.bincount(y[i].long(), minlength=c) for i in ids])
    shift = float((counts / k - overall).abs().sum(1).mean() * .5)
    return base | dict(
        groups=g, k=k, trial=trial, profile=profile, coverage=ids.unique().numel() / n, fraction=k * g / n,
        shift=shift, route_max=float(mass.amax(1).mean()), visits=float((mass > 0).float().sum(1).mean()),
    )


@torch.no_grad()
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    """Predict without loading any evaluation labels in the inference functions."""
    clf, x, y, order = _features(batch, args.seed, args.encoder != "fp32")
    c, n = clf.n_classes_, len(y)
    name, split = batch[:2]
    base = _base(batch, c)
    full = _predict(clf, x, y, args.encoder)
    if args.sample_seeds[0] in trials:
        yield _meta(base), full.softmax(1).cpu().numpy()[:, order], clf.classes_
    memory = MetricMemory.fit(x[:n], y, c, args.seed, steps=args.steps)
    z = ((x[n:] - memory.mean) / memory.scale).clamp(-6, 6)
    nearest = nearest_keys(memory.bank, z, 32, 1 << 22, precision=memory.precision)
    jobs = list(itertools.product(args.profiles, trials))
    random.Random(bench._seed(name, split, "evidence")).shuffle(jobs)
    for profile, trial in jobs:
        g, pct = map(int, profile.split("/"))
        k = math.ceil(n * pct / (100 * g))
        plan = _layout("gate_continuous_value", x[:n], y, c, g, k, bench._seed(name, split, trial))
        if plan.ids.unique().numel() != g * k or plan.ids.shape != (g, k):
            raise ValueError("Visibility expects disjoint real contexts")
        weights = plan.layout.weights(x[n:])
        experts = torch.stack([
            _predict(clf, torch.cat((x[ids], x[n:])), y[ids], args.encoder) for ids in plan.ids
        ], dim=1)
        for policy in args.policies:
            mass = route_mass(weights, policy)
            scores = (mass.unsqueeze(-1) * experts).sum(1)
            evidence = Visibility.from_neighbors(nearest, y, c, plan.ids, mass, args.power)
            info = _stats(base, trial, profile, plan.ids, y, mass)
            for strategy, output in _methods(scores, full, evidence):
                # Dense diagnostic rows use all supports. Set their budget
                # fields truthfully even though their pairing key is profile.
                if strategy.startswith("dense_"):
                    row = _meta(base) | dict(profile=profile, trial=trial)
                else:
                    row = info
                meta = row | dict(strategy=strategy, policy=policy)
                yield meta, output.softmax(1).cpu().numpy()[:, order], clf.classes_
        print(name, trial, profile, flush=True)


# ---- Command line
def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--profiles", nargs="+", default=["2/75", "2/90", "4/90"])
    p.add_argument("--policies", nargs="+", choices=["top2", "soft", "mass90", "hard"], default=["top2"])
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[17, 71, 209])
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_test", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder", choices=["fp32", "first", "amp"], default="first")
    p.add_argument("--balance_jobs", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    return p


def _prepare(args: argparse.Namespace) -> None:
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not 0 <= args.shard < args.shards
            or min(args.max_train, args.max_test) < 0
            or any(len(set(v)) != len(v) for v in (args.profiles, args.policies, args.sample_seeds))
            or any(not re.fullmatch(r"(2|4|8|16)/[1-9][0-9]", s) for s in args.profiles)):
        raise ValueError("Invalid run name, trial, profile or shard")
    args.datasets, args.suite, args.max_features, args.min_train = "", "longdev", 0, 16384
    args.max_train, args.max_test = args.max_train or None, args.max_test or None


def main() -> None:
    """Score paired ablations on development queries only."""
    p = _parser()
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--power", type=float, default=1.)
    args = p.parse_args()
    _prepare(args)
    if args.steps < 0 or not 0 <= args.power <= 8:
        p.error("Invalid metric options")
    args.strategies = _strategies()
    _evaluate(args, _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
