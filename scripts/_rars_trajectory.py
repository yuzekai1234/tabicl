"""Single learner read: one boosting path on U for A, optionally refreshed on N only for Q.

    bash scripts/run_rars_lab.sh tree1 4 trajectory --source GNCELB --args mixed 7 384 --panel half1 --evidence hbank1

The readout can inspect prefix logits at fixed geometric checkpoints.
No validation label, early stopping, per-table hyperparameter, or TabICL gradient is used.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from catboost import CatBoostClassifier
from torch import Tensor

from _rars_balance import signal
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_probe import inputs
from _rars_reduce import fit
from _rars_tangent_kernel import measure
from tabicl._model._anchor_metric import SupportMap


# ---- One sequence of symmetric splits
def sequence(
    x: Tensor, y: Tensor, dst: Tensor, c: int, variant: str, depth: int, limit: int
) -> np.ndarray:
    """Use exactly the training rows supplied by the caller, including for marginal ranks."""
    if variant in ("mixed", "indicator", "hybrid"):
        mapper = SupportMap.fit(x, variant)
        u, v = mapper.apply(x), mapper.apply(dst)
    elif variant == "linear":
        u, v = x, dst
    else:
        raise ValueError(variant)
    x0, q0 = [np.ascontiguousarray(z.cpu().numpy(), dtype=np.float32) for z in (u, v)]
    loss = "MultiClassOneVsAll" if c>10 else "MultiClass" if c>2 else "Logloss"
    tree = CatBoostClassifier(iterations=limit, depth=depth, learning_rate=.075, loss_function=loss,
                              rsm=min(1., 96/u.size(1)), l2_leaf_reg=3, random_seed=123, thread_count=2,
                              allow_writing_files=False, verbose=False, border_count=128)
    tree.fit(x0, y.cpu().numpy())
    values = []
    for count in (limit//16, limit//4, limit):
        output = tree.predict_proba(q0, ntree_end=min(count, tree.tree_count_), thread_count=2)
        p = np.zeros((len(q0), c))
        p[:, tree.classes_.astype(int)] = output
        values.append(np.log(p + .001/c))
    return np.stack(values, 2)


def field(data: dict, variant: str, depth: int, limit: int) -> dict:
    """Paired mean, final stage, and calibrated multi-scale read."""
    u, y, dst, c, _, _, order, labels, ids = support(data)
    k = len(ids)
    obs = sequence(u, y, dst, c, variant, depth, limit)
    query = sequence(data["x"], labels, data["query"], c, variant, depth, limit)
    a, b = order.tensor_split(2)
    a, b = a.cpu().numpy(), b.cpu().numpy()
    active = labels[ids].cpu().numpy()
    cnt = torch.bincount(y, minlength=c).cpu().numpy()
    freq = torch.bincount(labels, minlength=c).cpu().numpy()
    out = {}
    for name, start, prior in (("path", 0, [.1, .3, .6]), ("end", 2, [1.])):
        design = obs[:, :, start:]
        init = np.array(prior)
        z = np.empty((len(dst), c))
        for tr, held in ((a, b), (b, a)):
            z[held] = fit(design[tr], active[tr], design[held], cnt + np.bincount(active[tr], minlength=c), init)
        z[k:] = fit(design[:k], active, query[:, :, start:], freq, init)
        out[name] = z.copy()
        z[k:] = fit(design[:k], active, design[k:], freq, init)
        out[name+"_u"] = z
    out["last"] = np.concatenate((obs[:k, :, -1], query[:, :, -1]))
    out["half"] = np.concatenate((obs[:k, :, -2], query[:, :, -2]))
    return {key: torch.as_tensor(t, device=u.device, dtype=torch.float32) for key, t in out.items()}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test reducing the complete second field to a single tree path."""
    bank = inputs(args, idx, data)
    tag, depth, limit = args.args
    options = field(data, tag, int(depth), int(limit))
    torch.save(dict(**options, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {key+"/alone": t[len(data["ids"]):] for key, t in options.items()}
    for source in args.source:
        z = signal(source, args, idx, data, bank, vs[0])
        for name, t in options.items():
            for label, item in measure(vs, data, raw, z, t).items():
                out[f"{source}/{name}/{label}"] = item
    return out
