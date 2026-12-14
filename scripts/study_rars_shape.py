"""Single conditional likelihood with bounded or variance-stabilized measurements.

    RARS_LAB=study_rars_shape bash scripts/run_rars_lab.sh shape1 4 shape \
        --panel bins1 --args population1 shells1 --source GC+NV+EBH+R:cat

Internal experiments only. No temperature adjustment, refitting of the trees
or selection of shape from the test batch. Preserve class order, sharing,
OOF supports and the final readout weights. Only the weak control halves the penalty.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Measurements, Readout, _newton, importance, pooled
from study_rars_frame import walsh
from study_rars_omission import augment
from _rars_unpool import rescale

CONFIGS = (
    "clip", "asinh", "asinh2", "squash", "log", "sqrt", "rational", "asinh_all", "asinh_tree",
    "tanh_all", "plain_all", "weighted", "weak", "restore", "basis", "paired",
)


# ---- One conditional estimator and a fixed feature map
def _transform(x: Tensor, kind: str) -> Tensor:
    if kind == "clip":
        return x.clamp(-3., 3.)
    if kind in ("asinh", "asinh_all", "restore", "weak", "asinh_tree"):
        return x.asinh()
    if kind == "asinh2":
        return 2.*(x/2.).asinh()
    if kind in ("squash", "tanh_all"):
        return 2.*(x/2.).tanh()
    if kind == "log":
        return x.sign()*x.abs().log1p()
    if kind == "sqrt":
        return x.sign()*x.abs().sqrt()
    if kind == "rational":
        return x * (1. + .25*x.square()).rsqrt()
    if kind in ("plain_all", "weighted", "plain"):
        return x
    if kind == "basis":
        return torch.stack([x, x.asinh()], -1).flatten(2)
    if kind == "paired":
        return torch.stack([2.*(x/2.).tanh(), x.sign()*x.abs().sqrt()], -1).flatten(2)
    raise ValueError(kind)


def _estimate(
    design: Measurements, labels: Tensor, pop: Tensor, weight: Tensor, test: Measurements, kind: str,
) -> tuple[Tensor, Tensor]:
    bias = (pop.float()+1.).log()
    bias -= bias.mean()
    widths = [t.size(2) for t in design]
    raw_tree = not kind.endswith("_all")
    last = len(widths)-int(raw_tree)
    vol = torch.cat([bias.new_full((w,), w**.5) for w in widths[:last]])
    x = torch.cat(design[:last], 2)
    mu, scale = x.mean(0), x.var(0).mean(0).sqrt().clamp_min(.1)
    if kind == "weighted":
        norm = weight[:, None, None]/weight.sum()
        mu = (x*norm).sum(0)
        scale = ((x-mu).square()*norm).sum(0).mean(0).sqrt().clamp_min(.1)
    factor = 2 if kind in ("basis", "paired") else 1
    if factor == 2:
        vol = vol.repeat_interleave(2) * 2.**.5
        widths = [w*factor if j < last else w for j, w in enumerate(widths)]
    t = _transform((x-mu)/scale, kind)
    del x
    if kind == "restore":
        vol = vol*t.var(0).mean(0).sqrt().clamp_min(.1)

    def combine(non_tree: Tensor, tree: Tensor) -> Tensor:
        if not raw_tree:
            return non_tree/vol
        logit = tree-bias[:, None]
        if kind == "asinh_tree":
            logit = 2.*(logit/2.).asinh()
        return torch.cat((non_tree/vol, logit), 2)

    x = combine(t, design[-1])
    del t
    theta = _newton(x, labels, weight / weight.mean(), bias, 2. if kind == "weak" else 4.)
    del x
    q = combine(_transform((torch.cat(test[:last], 2)-mu)/scale, kind), test[-1])
    parts = torch.stack([s.sum(2) for s in (q*theta[len(pop):]).split(widths, 2)], 2)
    z = bias + theta[:len(pop)] + parts.sum(2)
    return z-z.mean(1, keepdim=True), parts


def shaped(
    y: Tensor, u: Tensor, order: Tensor, a: Measurements, b: Measurements, n: Measurements, kind: str,
) -> Readout:
    """Estimate on the two permissible parts with equal class-balanced mass."""
    k, c = len(y), a[0].size(1)
    hist = torch.bincount(u, minlength=c)
    out = Readout(a[0].new_empty(len(a[0]), c), a[0].new_empty(len(a[0]), c, len(a)))
    first, second = order.tensor_split(2)
    for train, recv in ((first, second), (second, first), (order, slice(k, None))):
        target = y[train]
        pop = hist + torch.bincount(target, minlength=c)*(k/len(train))
        weight = torch.cat((.5*importance(target, pop), .5*importance(u, pop)))
        design = [torch.cat((v[train], r)) for v, r in zip(a, b, strict=True)]
        if isinstance(recv, slice):
            query = [.5*(v[k:] + r) for v, r in zip(a, n, strict=True)]
        else:
            query = [v[recv] for v in a]
        z, m = _estimate(design, torch.cat((target, u)), pop, weight, query, kind)
        out.logits[recv], out.parts[recv] = z, m
    return out


# ---- Evaluate each transformation with two frozen, paired delivery rules
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep both late controls and never inspect the current held-out labels."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    result = {}
    shift = [prior(v.y, ids, v.c) for v in vs]
    frozen = [v.forward() + s for v, s in zip(vs, shift)]
    for source in args.source:
        spec, tree = source.split(":")
        sets = read(*parts, spec, tree)
        for tag in ("original", *(args.args[2:] or CONFIGS)):
            args0 = y, u, order, *sets
            field = pooled(*args0) if tag == "original" else shaped(*args0, tag)
            z, m = field.logits, field.parts
            p = (z-prior(labels, ids, z.size(1))).softmax(1)
            phi = (m-m.mean(1, keepdim=True)).flatten(1)
            pi = torch.bincount(y, minlength=p.size(1)).float() / len(y)
            aux = rescale(phi, p-pi, order)
            heads, sketch = [], []
            for v, offset in zip(vs, shift):
                a, b, *_ = separate(v, y, p, m, order)
                heads.append(v.forward(.25*(a+b)[None]) + offset)
                factor = v.h[0, :v.k].float().norm()/(32.*v.k)**.5
                projection = aux @ walsh(aux.size(1), v.h.size(-1), p.device, 5119)
                sketch.append(v.forward((factor*projection)[None]) + offset)
            result[f"{source}/direct/{tag}"] = z[len(y):]
            for mode, values in (("off", frozen), ("on", heads), ("map", sketch)):
                result[f"{source}/60/{tag}_{mode}"] = soft(vs, values, z[len(y):], .60)
    return result


if __name__ == "__main__":
    probe.STUDIES.update(shape="study_rars_shape")
    lab.main()
