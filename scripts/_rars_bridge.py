"""Rebuild all U observations after a change of active rows.

    bash scripts/run_rars_lab.sh pure1 4 bridge --panel bins1 --evidence bbank1 \
        --source GNCELBR GNCRB --args pure 0.5 branch1

Share N-only raw scores after checking the split and the training population.
Neither an A-side prediction nor a calibrated query score may be reused.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from torch import Tensor

from _rars_branch import trajectory
from _rars_fidelity import choices
from _rars_joint_fit import group, solve
from _rars_lab import RUNS, View, work
from _rars_map import center, support
from _rars_orbit import paired
from _rars_probe import inputs
from _rars_quota import choose
from _rars_spread import new_view
from _rars_thin import thin
from _rars_transport import match


# ---- Fixed tree observation and held-out responsibilities
def extra(x: Tensor, y: Tensor, q: Tensor, c: int) -> Tensor:
    """Reuse the exact extra-tree probability convention of the previous reference."""
    tree = ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=123, max_depth=24, max_features="sqrt")
    tree.fit(x.cpu().numpy(), y.cpu().numpy())
    prob = np.zeros((len(q), c))
    prob[:, tree.classes_] = tree.predict_proba(q.cpu().numpy())
    return center(torch.as_tensor(np.log(prob+.002/c), device=x.device, dtype=torch.float32))


def assign(x: Tensor, y: Tensor, k: int, seed: int, policy: str, power: float) -> Tensor:
    """Change the kernel or the quota, not the number or order of real training slots."""
    init = choose(y, k, seed, power)
    if policy == "prior":
        return init
    if policy == "locked":
        return thin(x, y, init, seed)[0]
    if policy == "axis":
        return match(x, y, init, "axis", seed)
    return choices(x, y, init, seed, [policy])[policy]


# ---- A new matched context
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Recompute the entire measured field on U, including both external tree observations."""
    policy, power, run = args.args
    saved = torch.load(RUNS / run / f"{idx}.pt", weights_only=True, map_location="cuda")
    bank = inputs(args, idx, data)
    meta = data["meta"]
    if saved["key"] != meta["key"] or saved["assigned"] != meta["assigned"]:
        raise ValueError("Reference branch mismatch")
    x, y, k = data["x"], data["labels"], len(data["ids"])
    ids = assign(x, y, k, meta["seed"], policy, float(power))
    new_meta = dict(meta, assigned=work._hash(ids), cost=-1)
    sample = dict(meta=new_meta, x=x, query=data["query"], labels=y, ids=ids, actual=data["actual"])
    u, labels, dst, c, *_ = support(sample)
    scores = trajectory(u, labels, dst, c, 7, 320)
    cov = extra(u, labels, dst, c)
    fresh = torch.stack((scores[..., -1], cov), 2)
    query = torch.stack((saved["last"][k:], center(bank["full"][:, :, 1])), 2)
    ref = torch.cat((fresh[:k], query))
    inputs_new = torch.cat((x[ids], data["query"]))
    views = [new_view(model, v, inputs_new, v.mapping, ids, y) for v in vs]
    payload, start = [], 0.
    for view, state in zip(views, data["views"]):
        original = view.forward()
        start = start+original[:, view.mapping]
        payload.append(dict(state, raw=original, active=view.active, hidden=view.h))
    torch.save(dict(**sample, views=payload, omitted=fresh, mixed=ref), RUNS / args.name / f"{idx}.pt")
    tags = "".join(sorted(set("".join(args.source))))
    blocks, counts, order, y, ids = group(sample, tags)
    channels = dict(zip(tags, blocks))
    out = {"revised": start}
    for source in args.source:
        for how, tree in (("mixed", ref), ("omitted", fresh), ("single", fresh[..., :1])):
            z, parts = solve([channels[s] for s in source], y[ids], counts, order, tree, .5, 4., 0.)
            for label, value in paired(views, y, ids, z, parts, order, start).items():
                out[source+"_"+how+"/"+label] = value
    # The enclosing lab reports metadata from this dict after all calculations.
    data["meta"] = new_meta
    out["raw"] = start
    return out
