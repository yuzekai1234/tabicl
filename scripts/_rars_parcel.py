"""U split structure beside U class scores in the residual stream of the frozen ICL.

    bash scripts/run_rars_lab.sh parcel1 4 parcel --panel half1 --evidence hbank1 --source jac1.GNCELBR --args cut1.CEA

Use the exact same CatBoost fit as the original reference on U. Extract its
individual updates before pooling and a random sketch of its leaf kernel. The
folds, numerical outputs, visible support and label order remain fixed.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from catboost import CatBoostClassifier
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_channels import project
from _rars_counter2 import render
from _rars_gain import compare
from _rars_lab import View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- Recover sufficient leaf membership and signed update coordinates
def path(x: Tensor, y: Tensor, target: Tensor, c: int, reference: Tensor) -> tuple:
    """Recompute the omitted subset only. Check against the paired pre-calibration reference."""
    u, dst = [np.ascontiguousarray(v.cpu().numpy(), dtype=np.float32) for v in (x, target)]
    tree = CatBoostClassifier(iterations=150, learning_rate=.13, depth=6,
                              loss_function="MultiClassOneVsAll" if c > 10 else "MultiClass" if c > 2 else "Logloss",
                              rsm=min(1., 80 / u.shape[1]), l2_leaf_reg=2, random_seed=123,
                              thread_count=3, allow_writing_files=False, verbose=False, border_count=64)
    tree.fit(u, y.cpu().numpy())
    observed = np.zeros((len(reference), c))
    classes = tree.classes_.astype(int)
    observed[:, classes] = tree.predict_proba(dst[:len(reference)], thread_count=3)
    error = np.abs(np.log(observed + .002/c) - reference.cpu().numpy()).max()
    if error > .0001:
        raise ValueError(("The tree refit does not match", float(error)))
    counts = tree.get_tree_leaf_counts().astype(np.int64)
    offsets = counts.cumsum()-counts
    ids = tree.calc_leaf_indexes(dst, thread_count=3).astype(np.int64) + offsets
    # Compute the empirical count from the observed U routes for every class layout.
    leaf_ids = tree.calc_leaf_indexes(u, thread_count=3).astype(np.int64) + offsets
    mass = np.bincount(leaf_ids.ravel(), minlength=int(counts.sum()))
    values = tree.get_leaf_values().reshape(int(counts.sum()), -1)
    delta = np.zeros((len(values), c))
    if values.shape[1] == 1:
        delta[:, classes[-1]] = values[:, 0]
    else:
        delta[:, classes] = values
    return (torch.as_tensor(ids, device=x.device), torch.as_tensor(delta, device=x.device, dtype=x.dtype),
            torch.as_tensor(mass, device=x.device, dtype=x.dtype))


def sketch(ids: Tensor, updates: Tensor, size: Tensor, k: int) -> dict:
    """Embed the leaf kernel and an update-weighted kernel without a receiver-by-receiver Gram."""
    seed = torch.Generator(device=ids.device).manual_seed(157)
    new = torch.randn(len(updates), 512, generator=seed, device=ids.device)
    coded = {}
    for label, basis in (("leaf", new), ("impact", new*updates.norm(dim=1, keepdim=True)),
                         ("mass", new*(1.+size[:, None]).rsqrt())):
        vec = torch.cat([basis[part].sum(1) for part in ids.split(256)])
        coded[label] = vec-vec[:k].mean(0)
    split = (len(ids), updates.shape[1])
    for tag, step in (("early", False), ("stripe", True)):
        values = updates.new_empty((*split, 15))
        for start in range(0, len(ids), 512):
            part = updates[ids[start:start+512]]
            values[start:start+len(part)] = torch.stack([p.sum(1) for p in
                ([part[:, i::15] for i in range(15)] if step else part.tensor_split(15, 1))], -1)
        values -= values[:k].mean(0)
        coded[tag] = center(values)
    return coded


# ---- Fixed late pool, leaf- and class-relative alternatives
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test whether frozen reasoning can learn from a shared partition geometry or per-tree innovations."""
    x, u, target, c, _, _, order, labels, ids = support(data)
    bank = inputs(args, idx, data)
    ptr, updates, size = path(x, u, target, c, bank["u"][:len(ids), :, 0])
    geometry = sketch(ptr, updates, size, len(ids))
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    shift = prior(labels, ids, c)
    p, q = [(v-shift).softmax(1) for v in (z, t)]
    scores, adj = Counter(), 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        y = v.mapping[labels[ids]]
        base = render(v, y, "center")
        base = base - base.mean(0)
        a, b = v.project(p), v.project(q)
        pi = F.one_hot(y, v.c).float().mean(0)
        def log(value: Tensor) -> Tensor:
            return value.clamp_min(1.e-4).log()
        ref = (.5*(a+b)-pi) @ base
        main = .5*rescale((.5*(log(a)+log(b))-log(pi)) @ base, ref, order)
        opts = {"main": main}
        signals = {key: z for key, z in geometry.items() if z.ndim == 2}
        for key in ("stripe", "early"):
            pieces = project(v, geometry[key], q)
            signals[key] = rotate(pieces, base, "roll", 0)
            signals[key+"_null"] = rotate(pieces-pieces.mean(2, keepdim=True), base, "roll", 0)
        for key, message in signals.items():
            vec = rescale(message, ref, order)
            for scale in (.25, .5):
                label = f"{key}_{scale}"
                opts[label] = scale*vec
                opts[label+"_both"] = main+scale*vec
        for tag, effect in opts.items():
            scores[tag] += v.forward(effect[None])[:, v.mapping]
    out = compare(data, z, t, adj, raw, scores)
    return {key: val for key, val in out.items() if key.split("/")[0] in ("only", "mid", "fit")}
