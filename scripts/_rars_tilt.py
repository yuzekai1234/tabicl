"""Use U to define the sampling measure of the real K keys inside frozen ICL.

    bash scripts/run_rars_lab.sh tilt1 8 tilt --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

A log weight applied to every attention head acts as a fractional multiplicity.
No key, value, support label, or position is added. SSMax still sees exactly K.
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
from _rars_counter2 import render
from _rars_gain import compare
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior


# ---- All heads use the same measure
@contextmanager
def weighted(v: View, bias: Tensor, depth: str) -> Iterator[None]:
    """Broadcast a vector in the active index. Keep the underlying mask strided."""
    layers = v.pred.tf_icl.blocks
    chosen = {"all": layers, "first": layers[:3], "middle": layers[3:9], "last": layers[-3:]}[depth]
    mask = F.pad(bias.float()[None], (0, (-v.k) % 16))[:, :v.k]
    calls = []
    def put(module, inputs, kw):
        if kw.get("key_padding_mask") is not None or kw.get("attn_mask") is not None:
            raise ValueError("Conflicting attention mask")
        calls.append(1)
        kw["key_padding_mask"] = mask
        return inputs, kw
    handles = [layer.attn.register_forward_pre_hook(put, with_kwargs=True) for layer in chosen]
    try:
        yield
        if len(calls) != len(chosen):
            raise ValueError("Incorrect count of interventions")
    finally:
        for handle in handles:
            handle.remove()


def measures(p: Tensor, q: Tensor, target: Tensor) -> dict:
    """Direct importance, centered surprise, confidence, and uncertainty."""
    a = .5*(p+q)
    hot = F.one_hot(target, p.shape[1]).float()
    freq = hot.mean(0)
    good = (a*hot).sum(1)
    evidence = (good.clamp_min(.005).log() - freq[target].log()).clamp(-4., 4.)
    active = (good - freq[target])
    margin = (a.square().sum(1)-2.*good+1.)
    noise = 1.-a.square().sum(1)
    agreement = (p-q).abs().sum(1)
    results = {"zero": torch.zeros_like(good), "correct": active, "error": margin, "disagree": agreement,
               "uncertain": noise, "stable": -noise}
    for s in (-1., -.5, -.25, .25, .5, 1.):
        bias = s*evidence
        results[f"e{s}"] = bias
        mass = (hot.T @ bias.exp()) / hot.sum(0).clamp_min(1.)
        results[f"c{s}"] = bias - mass[target].log()
    return results


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Include a zero mask to separate backend-level precision drift."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    ids, labels = data["ids"], data["labels"]
    shift = prior(labels, ids, z.size(1))
    arms, correction = Counter(), 0.
    for v in vs:
        correction = correction + prior(v.y, ids, v.c)[v.mapping]
        p, q = [v.project((src-shift).softmax(1)) for src in (z, t)]
        y = v.mapping[labels[ids]]
        freq = F.one_hot(y, v.c).float().mean(0)
        delta = .5*((.5*(p+q)-freq) @ render(v, y, "center"))[None]
        arms["value"] += v.forward(delta)[:, v.mapping]
        weight = measures(p[:v.k], q[:v.k], y)
        for layer in ("all", "first", "last"):
            for key, bias in weight.items():
                if layer != "all" and key not in ("c-0.5", "c0.5", "e-0.5", "e0.5"):
                    continue
                with weighted(v, bias, layer):
                    arms[layer+"_"+key] += v.forward()[:, v.mapping]
                if layer == "all" and key in ("c-0.5", "c0.5", "e-0.5", "e0.5", "zero"):
                    with weighted(v, bias, layer):
                        arms["both_"+key] += v.forward(delta)[:, v.mapping]
    return compare(data, z, t, correction, raw, arms)
