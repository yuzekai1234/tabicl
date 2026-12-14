"""Condition the original input geometry using the very same U score gradient kernel.

    bash scripts/run_rars_lab.sh steer1 8 precondition --source jac1.GNCELBR --args cut1.CEA --panel half1 --evidence hbank1

No extra token. Each raw column keeps its identity and receives a continuous
adjustment induced by the gradient covariance. Contrast a deterministic feature shift.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_design import encode
from _rars_gain import compare
from _rars_kernel import Field, axis
from _rars_lab import View
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_tangent_kernel import simple
from tabicl._model._anchor_metric import SupportMap


# ---- Same derivative as the gradient kernel
def metrics(x: Tensor, y: Tensor, target: Tensor, c: int) -> dict:
    """Apply the learned covariance as a residual edit to the raw column basis."""
    mapping = SupportMap.fit(x, "hybrid")
    a, b = mapping.apply(x), mapping.apply(target)
    center, std = a.mean(0), a.std(0).clamp_min(.001)
    u, v = [((part-center)/std).clamp(-4, 4)/a.size(1)**.5 for part in (a, b)]
    gen = torch.Generator(device=x.device).manual_seed(815)
    use = torch.randperm(len(u), generator=gen, device=u.device)[:3072]
    matrix = x.new_ones(u.size(1))
    truth = F.one_hot(y[use], c).float()
    for _ in range(2):
        model = Field.fit(u[use], truth, matrix)
        matrix = axis(model.agop(u[use]), False, .25)
    d = x.size(1)
    def shift(mat: Tensor, rate: float, scaled: bool) -> Tensor:
        an, bn = Field.map(u, mat)[:, :d], Field.map(v, mat)[:, :d]
        if scaled:
            step = (bn-an.mean(0))/an.std(0).clamp_min(1.e-5)
        else:
            step = (bn-an.mean(0))/an.std(0).square().mean().sqrt().clamp_min(1.e-5)
        return target.lerp((center[:d]+step*std[:d]).clamp(-6., 6.), rate)
    if matrix.ndim == 2:
        shuffled = matrix.roll(1, 1)
        magnitude = (matrix @ matrix.T).diagonal().sqrt()
        strong = matrix @ matrix.T
    else:
        shuffled = matrix.roll(1)
        magnitude, strong = matrix, matrix.square()
    angles = {}
    for tag, mat, norm in (("metric", matrix, True), ("squared", strong, True), ("scale", matrix, False),
                           ("rolled", shuffled, True), ("axis", magnitude, False)):
        for rate in (.25, .75):
            angles[tag + str(rate)] = shift(mat, rate, norm)
    return angles


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Apply one geometric change before normal encoding. Cache reuse is a development convenience only."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    u, y, q, c, _, _, _, labels, ids = support(data)
    options = metrics(u, y, q, c)
    log_ratio = prior(labels, ids, c)
    scores, corr = Counter(), 0.
    for v in vs:
        y = v.y[ids]
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        delta = simple(v, labels[ids], z, t, log_ratio)
        scores["common"] += v.forward(delta)[:, v.mapping]
        for key, design in options.items():
            new = encode(model, design, y) - v.h.float()
            scores[key] += v.forward(new)[:, v.mapping]
            scores[key+"_both"] += v.forward(new+delta)[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: val for key, val in out.items() if key.split("/")[0] in ("only", "mid", "fit")}
