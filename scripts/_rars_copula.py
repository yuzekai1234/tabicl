"""Training-fold rank calibration of raw and tree measurements.

Use through study_rars_scope.py --args ... copula. One common calibration
is estimated with a fixed class prior. No query set ranks are used.
"""

from __future__ import annotations

from unittest.mock import patch

import torch
from torch import Tensor

import _rars_value_fit as likelihood
from _rars_evidence_transform import regularize
from _rars_lab import View
from _rars_latin import soft
from study_rars_scope import heads


def _rank(src: Tensor, dest: Tensor) -> tuple[Tensor, Tensor]:
    n = len(src)
    train = src.movedim(0, 2).contiguous()
    ref = train.sort(2).values

    def normal(x: Tensor) -> Tensor:
        left = torch.searchsorted(ref, x)
        right = torch.searchsorted(ref, x, right=True)
        rank = ((left + right + 1.).float() / (n + 1.)) - 1.
        return 2.**.5 * torch.erfinv(rank).movedim(2, 0).contiguous()

    return normal(train), normal(dest.movedim(0, 2).contiguous())


def copula(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    """Contrast semiparametric, pure and combined transforms using identical evidence."""
    groups = [regularize(d, "base_root") for d in design]
    raw = heads(vs, labels, ids, order, None)
    estimate = likelihood.estimate
    results = {}
    for mode in ("base", "all", "non_tree", "only_tree", "replace", "both_tree", "both", "both_global"):
        def fit(x: list, y: Tensor, pop: Tensor, q: list, penalty: float, weights: Tensor) -> tuple:
            src, receiver = [], []
            for j, (a, b) in enumerate(zip(x, q, strict=True)):
                tree = j == len(q)-1
                active = {"base": False, "only_tree": tree, "all": True, "replace": not tree,
                          "non_tree": not tree, "both_tree": tree, "both": True,
                          "both_global": j in (0, 1, 3)}[mode]
                if active:
                    t, r = _rank(a, b)
                    if tree:
                        bias = (pop.float() + 1.).log()
                        shift = (bias - bias.mean())[:, None]
                        t = t - t.mean(1, keepdim=True) + shift
                        r = r - r.mean(1, keepdim=True) + shift
                    if mode.startswith("both") or mode == "non_tree":
                        a, b = torch.cat((a, t), 2), torch.cat((b, r), 2)
                    else:
                        a, b = t, r
                src.append(a)
                receiver.append(b)
            return estimate(src, y, pop, receiver, penalty, weights)

        with patch.object(likelihood, "estimate", fit):
            r = likelihood.pooled(labels[ids], u, order, *groups)
        written = heads(vs, labels, ids, order, r)
        for name, fields in (("on", written), ("off", raw)):
            results[f"60/{mode}_{name}"] = soft(vs, fields, r.logits[len(ids):], .6)
    return results
