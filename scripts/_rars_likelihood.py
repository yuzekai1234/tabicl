"""Move relative evidence into query-key similarity, with an explicit predictability correction.

    bash scripts/run_rars_lab.sh odds1 8 odds --panel half1 --evidence hbank1 --source jac1.GNCELBR --args cut1.CEA

Two independent observations sharing a class have likelihood ratio
sum_c p_i(c) p_j(c) / pi(c) relative to independent classes. This motivates
a log probability bias. Independence is a model, not asserted for real data.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_gain import compare
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_tangent_kernel import simple
from tabicl._model import attention


# ---- Native similarity
@contextmanager
def masked(
    p: Tensor, key: Tensor, pi: Tensor, mode: str, layers: tuple, scale: float,
) -> Iterator[None]:
    """Bias only the current tile, retaining the original number of keys."""
    calls = []
    original = attention.bounded_sdpa
    y = key.long()
    prior = pi.float().clamp_min(.0001)
    carrier = p[:len(y)]
    def record(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, dropout_p: float) -> Tensor:
        index = len(calls)
        calls.append(True)
        if index not in layers:
            return original(q, k, v, mask, dropout_p)
        if mask is not None or dropout_p or k.size(-2) != len(key) or q.size(-2) != len(p):
            raise ValueError("Invalid hidden cache")
        pieces = []
        width = max(16, 2**22//len(key))
        for x, post in zip(q.split(width, -2), p.split(width)):
            with torch.autocast("cuda", enabled=False):
                pred = post/prior
                shared = (pred @ carrier.T).clamp_min(.001)
                log = shared.log()
                if mode == "zero":
                    bias = torch.zeros_like(shared)
                elif mode == "match":
                    bias = log
                elif mode == "res":
                    bias = pred.clamp_min(.001).log()[:, y] - log
                elif mode == "grad":
                    bias = (pred[:, y]-shared).clamp(-4., 4.)
                elif mode == "prob":
                    bias = (shared-1.).clamp(-4., 4.)
                elif mode == "joint":
                    bias = (.5*shared+.5*pred[:, y]).log()
                else:
                    raise ValueError(mode)
                bias = F.pad((bias*scale).to(q.dtype), (0, (-len(y)) % 16))[:, :len(y)]
            pieces.append(original(x, k, v, bias[None, None], 0.))
        return torch.cat(pieces, dim=-2)
    attention.bounded_sdpa = record
    try:
        yield
        if len(calls) != 12:
            raise ValueError("Mismatch in backbone structure")
    finally:
        attention.bounded_sdpa = original


def intervention(v: View, p: Tensor, y: Tensor, delta: Tensor) -> dict:
    """Test predicted and real key likelihoods jointly and separately."""
    prior = F.one_hot(y, p.shape[1]).float().mean(0)
    out = {"common": v.forward(delta)}
    for loc in ((0,), (3,), (8,), (0, 1, 2)):
        for mode in ("zero", "match", "res", "grad", "prob", "joint"):
            if len(loc)>1 and mode not in ("match", "res"):
                continue
            if loc != (0,) and mode in ("zero", "grad", "prob", "joint"):
                continue
            for strength in ([.25, 1.] if loc == (0,) else [.5]):
                if mode == "zero" and strength == .25:
                    continue
                label = f"{mode}_{loc[0]}x{len(loc)}_{strength}"
                with masked(p, y, prior, mode, loc, strength):
                    out[label] = v.forward()
                if mode in ("match", "res"):
                    with masked(p, y, prior, mode, loc, strength):
                        out[label+"_both"] = v.forward(delta)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare predictions with the same task-level late calibration."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    ids, labels = data["ids"], data["labels"]
    adjust = prior(labels, ids, z.shape[1])
    p = (.5*(z+t)-adjust).softmax(1)
    scores, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        delta = simple(v, labels[ids], z, t, adjust)
        for name, pred in intervention(v, p, labels[ids], delta).items():
            scores[name] += pred[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: val for key, val in out.items() if key.split("/")[0] in ("only", "mid", "fit", "avg")}
