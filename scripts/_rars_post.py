"""Upper envelope of fixed and training-only calibrated late fusion, at matched weights.

    bash scripts/run_rars_lab.sh post1 8 post --panel half1 --evidence hbank1 --source GNCELB --args cut1.CEA

All calibrated scalings are obtained using the two out-of-fold context fields.
They are only applied to the final late scores. No receiver's own label can
therefore enter the field written to its hidden state through this calibration.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_lab import View
from _rars_probe import inputs
from _rars_reduce import score


# ---- OOF reliability on a pair of observations
def _fit(fields: Tensor, y: Tensor, total: Tensor, ridge: float, offset: bool) -> Tensor:
    p, c = fields.shape[2], fields.shape[1]
    prior = (total.float()+.5).log()
    prior = prior-prior.mean()
    w = fields.new_ones(p)/p
    x = fields-fields.mean(1, keepdim=True)-prior[:, None]
    if offset:
        x = torch.cat((x, prior.expand(len(x), -1)[..., None]), dim=2)
        w = torch.cat((w, w.new_zeros(1)))
    target = F.one_hot(y, c).float()
    importance = (total/target.sum(0).clamp_min(1))[y]
    importance /= importance.mean()
    origin = w
    ident = torch.eye(len(w), device=w.device)
    design = x[:len(y)]
    for _ in range(8):
        prob = (prior + design @ w).softmax(1)
        grad = design.flatten(0, 1).T @ ((prob-target)*importance[:, None]).flatten()
        centered = design-(design*prob[..., None]).sum(1, keepdim=True)
        fisher = centered.flatten(0, 1).T @ (centered*(importance[:, None]*prob)[..., None]).flatten(0, 1)
        step = torch.linalg.solve(fisher+ridge*ident, grad+ridge*(w-origin))
        w = (w - step.clamp(-.5, .5)).clamp(-.5, 2.5)
    return prior + x[len(y):] @ w


def _pool(z: Tensor, t: Tensor, y: Tensor, total: Tensor) -> dict:
    m = len(y)
    pair = torch.stack((z, t), 2)
    out = {"avg": pair[m:].mean(-1)}
    out["prob"] = (.5*(z[m:].softmax(1)+t[m:].softmax(1))).clamp_min(1.e-16).log()
    for r in (4., 32.):
        out["axis" + str(r)] = _fit(pair, y, total, r, False)
        out["bias" + str(r)] = _fit(pair, y, total, r, True)
        out["temp" + str(r)] = _fit(pair.mean(-1, keepdim=True), y, total, r, False)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Evaluate identical weight grids for both branches. Scale probes never affect the logits in the next arm."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    labels, ids = data["labels"], data["ids"]
    direct = _pool(z, t, labels[ids], torch.bincount(labels, minlength=z.size(1)))
    arms = score(vs, data, raw, z, t)
    result = {}
    for path in ("off", "pair"):
        deep = arms["only/" + path]
        for name, source in direct.items():
            for w in (40, 50, 60, 70, 80):
                blend = deep.lerp(source, w*.01)
                result[f"{name}_{w}/{path}"] = blend
                if name in ("avg", "prob"):
                    mixture = deep.softmax(1).lerp(source.softmax(1), w*.01)
                    result[f"soft{name}_{w}/{path}"] = mixture.clamp_min(1.e-16).log()
            if name == "avg":
                for w in (50, 70):
                    blend = deep.lerp(source, w*.01)
                    for temp in (.7, .8, .9, 1.1, 1.2, 1.3):
                        result[f"scale{temp}_{w}/{path}"] = blend/temp
    return result
