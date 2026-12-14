"""Column quadrature on A with U masses, after compiling the first low-dimensional moment.

    bash scripts/run_rars_lab.sh raking1 4 measure --panel half1 --evidence hbank1 --source jac1.GNCELBR --args cut1.CEA

Only the actual selected columns carry residual tokens. Later induction
summaries may receive different per-key log masses derived before inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor

from _rars_balance import signal
from _rars_gain import compare
from _rars_induce import compute, replace
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import new_view
from _rars_tangent_kernel import simple


# ---- One and three-dimensional quadrature
def weights(groups: Tensor, y: Tensor, ids: Tensor, classes: int) -> dict:
    """Iterative adjustment toward marginal totals and coarsened joint totals."""
    g, n = groups.shape[:2]
    k = len(ids)
    joint = torch.zeros((g, n), dtype=torch.long, device=y.device)
    label = y.expand(g, -1)
    small = min(8, max(2, round((k/classes)**(1./groups.size(-1)))))
    many = min(64, max(4, round((k/classes)**.5)))
    codes = []
    for a in groups.unbind(2):
        ref = a.contiguous()
        rank = ref.sort(1).values
        mid = torch.searchsorted(rank, ref) + torch.searchsorted(rank, ref, right=True)
        codes.append((label*many + (mid*many//(2*n)).clamp_max(many-1), classes*many))
        joint = joint*small+(mid*small//(2*n)).clamp_max(small-1)
    joint = joint*classes + label

    def rake(w: Tensor, address: Tensor, bins: int) -> Tensor:
        active = address[:, ids]
        true = w.new_zeros(g, bins).scatter_add_(1, address, torch.ones_like(address, dtype=w.dtype))
        estimate = w.new_zeros(g, bins).scatter_add_(1, active, w)
        return w*(true/estimate.clamp_min(.01)).gather(1, active)

    init = groups.new_full((g, k), n/k)
    balanced = rake(init, label, classes)
    simple = balanced
    for _ in range(2):
        for index, size in codes:
            simple = (simple * rake(simple, index, size)).sqrt()
        simple = rake(simple, label, classes)
    boxes = rake(rake(balanced, joint, classes*small**groups.size(-1)), label, classes)
    return {"zero": init, "class": balanced, "rake": simple, "boxes": boxes}


def _patch(mod, w: Tensor):
    offset = 0
    original = mod.forward
    def forward(query: Tensor, k: Tensor, v: Tensor) -> Tensor:
        nonlocal offset
        size = query.size(1)
        bias = w[offset:offset+size]
        offset += size
        return original(query, k, v, key_padding_mask=bias[None])
    return forward


@contextmanager
def weighted(col, first: Tensor, weight: Tensor, length: int) -> Iterator[None]:
    """Apply the selected reference length and log mass in later inducing attention."""
    with replace(col, first), ExitStack() as stack:
        for layer in col.tf_col.blocks[1:]:
            block = layer.multihead_attn1
            stack.enter_context(patch.object(block, "forward", _patch(block, weight)))
            module = block.attn.ssmax_layer
            if module is not None:
                def size(q: Tensor, n: int, f=module.forward) -> Tensor:
                    return f(q, length)
                stack.enter_context(patch.object(module, "forward", size))
        yield


def modes(col, x: Tensor, ids: Tensor, v: View) -> Iterator[tuple]:
    """Control artificial length, class proportion and per-key information."""
    y, c, k = v.y.long(), v.c, v.k
    shift = prior(y, ids, c)
    groups = col.feature_grouping(x[None])[0].transpose(0, 1)
    masses = [weights(tile, y, ids, c) for tile in groups.split(max(1, (1<<21)//len(y)))]
    values = {key: torch.cat([block[key] for block in masses]).log() for key in masses[0]}
    base = compute(col, x[ids], y[ids], c, k)
    yield "base", base, torch.zeros_like(values["zero"]), k
    for name, adj, length in (("natural", None, len(x)), ("balanced", -shift[y], k)):
        first = compute(col, x, y, c, length, adj)
        for tag, value in values.items():
            logmass = value
            if name == "balanced":
                if tag == "class":
                    continue
                if tag != "zero":
                    logmass = value - values["class"]
            yield name+"_"+tag, first, logmass, length


# ---- No change to subsequent row or ICL operations
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """All log masses and induced summaries are support-only."""
    ids, y, x = data["ids"], data["labels"], data["x"]
    inputs_x = torch.cat((x[ids], data["query"]))
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    shift = prior(y, ids, z.size(1))
    col = model.col_embedder
    scores, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        scores["common"] += v.forward(simple(v, y[ids], z, t, shift))[:, v.mapping]
        for key, first, weight, length in modes(col, x, ids, v):
            with weighted(col, first, weight, length):
                new = new_view(model, v, inputs_x, v.mapping, ids, y)
            scores[key] += new.forward()[:, v.mapping]
            scores[key+"_both"] += new.forward(simple(new, y[ids], z, t, shift))[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: val for key, val in out.items() if key.split("/")[0] in ("only", "mid", "fit")}
