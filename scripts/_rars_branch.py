"""Read one tree trajectory on numeric coordinates plus membership tests.

    bash scripts/run_rars_lab.sh branch1 4 branch --panel bins1 --evidence bbank1 \
        --source GNCELBR --args 7 320

The tree is a diagnostic coordinate for a single calibrator, not a new vote.
All coordinates for A come from U. The tree used for queries is fitted on N.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from catboost import CatBoostClassifier
from torch import Tensor

from _rars_joint_fit import group, observation, solve
from _rars_lab import RUNS, View
from _rars_law import controls
from _rars_map import center, support
from _rars_probe import inputs
from tabicl._model._anchor_metric import SupportMap


# ---- Empirical partitions
def trajectory(x: Tensor, y: Tensor, dst: Tensor, c: int, depth: int, limit: int) -> Tensor:
    """Retain original thresholds even when membership tests are available."""
    mapper = SupportMap.fit(x, "indicator")
    def matrix(t: Tensor) -> np.ndarray:
        membership = (t[:, mapper.features] == mapper.markers).float()
        return np.ascontiguousarray(torch.cat((t, membership), 1).cpu().numpy(), dtype=np.float32)

    train, query = matrix(x), matrix(dst)
    loss = "MultiClassOneVsAll" if c > 10 else "MultiClass" if c > 2 else "Logloss"
    tree = CatBoostClassifier(
        iterations=limit, depth=depth, learning_rate=.1, loss_function=loss,
        rsm=min(1., 96/train.shape[1]), l2_leaf_reg=3, random_seed=123, thread_count=2,
        allow_writing_files=False, verbose=False, border_count=128,
    )
    tree.fit(train, y.cpu().numpy())
    values = []
    for count in (limit//4, limit//2, limit):
        output = tree.predict_proba(query, ntree_end=min(count, tree.tree_count_), thread_count=2)
        p = np.zeros((len(query), c))
        p[:, tree.classes_.astype(int)] = output
        values.append(np.log(p + .001/c))
    return center(torch.as_tensor(np.stack(values, 2), dtype=torch.float32, device=x.device))


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test whether one learner with several checkpoints can replace several independent learners."""
    depth, limit = map(int, args.args)
    x, u, q, c, _, _, order, y, ids = support(data)
    obs = trajectory(x, u, q, c, depth, limit)
    fit = trajectory(data["x"], y, data["query"], c, depth, limit)
    signals = torch.cat((obs[:len(ids)], fit))
    bank = inputs(args, idx, data)
    extra = observation(data, bank, vs[0], "E", args, idx)
    blocks, count, order, y, ids = group(data, args.source[0])
    last, mid = signals[:, :, -1:], signals[:, :, 1:2]
    payload = dict(last=last[:, :, 0], middle=mid[:, :, 0], path=signals, old=obs, key=data["meta"]["key"],
                   assigned=data["meta"]["assigned"])
    torch.save(payload, RUNS / args.name / f"{idx}.pt")
    out = {}
    for tag, tree in (("last", last), ("mid", mid), ("path", signals), ("lastU", obs[:, :, -1:]),
                      ("extra", torch.cat((last, extra), 2)), ("pathE", torch.cat((signals, extra), 2))):
        z, parts = solve(blocks, y[ids], count, order, tree, .5, 4., 0.)
        scores = controls(vs, y, ids, z, parts, order, raw)
        for name, val in scores.items():
            out[tag+"/"+name] = val
    return out
