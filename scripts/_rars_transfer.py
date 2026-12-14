"""Pre-ICL label transport through the first attention map.

    bash scripts/run_rars_lab.sh direct1 12 direct --source cat sparse joint metric2

Only the first attention logits are modified. The stored bias is a table of size
(K+Q) times C, indexed in blocks at inference. The original keys carry real rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor

from _rars_design import _observation
from _rars_lab import RUNS, View
from _rars_probe import inputs
from _selective_signal import _strength
from tabicl._model import attention
from tabicl._model._anchor_posterior import Pullback


# ---- Shared intervention
@contextmanager
def steer(log_weight: Tensor, classes: Tensor, which: tuple[int, ...] = (0,)) -> Iterator[None]:
    """Bound memory without extra attention or a query-dependent context."""
    original = attention.bounded_sdpa
    calls = []

    def change(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, dropout_p: float) -> Tensor:
        calls.append(q.shape[-2])
        if len(calls) - 1 not in which:
            return original(q, k, v, mask, dropout_p)
        if mask is not None or dropout_p or q.size(-2) != len(log_weight) or k.size(-2) != len(classes):
            raise ValueError("Unexpected first attention shape")
        chunk = max(1, 2**24 // k.shape[-2])
        parts = []
        for piece, weight in zip(q.split(chunk, -2), log_weight.split(chunk)):
            bias = weight.to(q.dtype).index_select(1, classes)
            parts.append(original(piece, k, v, bias[None, None], 0.))
        return torch.cat(parts, dim=-2)

    attention.bounded_sdpa = change
    try:
        yield
        if len(calls) != 12:
            raise ValueError(f"Unexpected native calls {calls}")
    finally:
        attention.bounded_sdpa = original


def evidence(source: str, args: argparse.Namespace, idx: int, data: dict, bank: dict, i: int, v: View) -> tuple:
    """One fixed field with data provenance checks."""
    if source in ("cat", "extra", "joint", "sparse", "mix0", "mix1"):
        z = _observation(source, bank, i, v)
    else:
        if "." in source:
            run, key = source.split(".", 1)
        else:
            run, key = "krr1", source
        row = torch.load(RUNS / run / f"{idx}.pt", map_location="cuda", weights_only=True)
        if any(data["meta"][s] != row[s] for s in ("key", "assigned")):
            raise ValueError("Incorrect row ordering")
        z = row[key]
        if run.startswith("krr"):
            z = (z.clamp_min(0.) + .02 / z.shape[1]).log()
    y = (v.y if source == "sparse" else data["labels"])[data["ids"]].long()
    return z, y


def transport(v: View, z: Tensor, y: Tensor, mode: str) -> dict:
    """Compare an absolute and a residual class odds message in the same row space."""
    k, c = v.k, z.shape[1]
    prior = (torch.bincount(y, minlength=c) + .5) / (k + .5 * c)
    h = v.h[0].float()
    p = z.softmax(1)
    log = (p.log() - prior.log()).clamp(-3., 3.)
    p0 = (p - prior)
    terms = {"log": log, "bayes": (.5 * (1 + p / prior)).log(), "diff": 4. * p0}
    out = {}
    if mode == "direct":
        for label, b in terms.items():
            for a in (.5, 1., 2.):
                with steer(a * b, y):
                    out[f"{label}_{a}"] = v.forward()
        for name, b in (("query", log.clone()), ("support", log.clone())):
            if name == "query":
                b[:k] = 0.
            else:
                b[k:] = 0.
            with steer(b, y):
                out[name] = v.forward()
    else:
        for label in ("log", "diff"):
            b = terms[label]
            fit = Pullback.fit(h[:k], b[:k])
            native = (h - fit.center) @ fit.read
            shift = b - fit.offset
            innovation = shift - native
            msg = (innovation @ fit.write)[None]
            gain = _strength(z[:k]).sqrt()
            for key, signal, delta in (
                ("res", innovation, None),
                ("half", shift - .5 * native, None),
                ("aligned", innovation, gain * msg),
                ("joint", b, .5 * gain * msg),
                ("rep", b * 0., gain * msg),
            ):
                with steer(signal, y):
                    out[f"{label}_{key}"] = v.forward(delta)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Reference paired interventions on the internal holdout only."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for name, pred in transport(v, z, y, args.mode).items():
                out[source + "/" + name] += pred[:, v.mapping]
    return out
