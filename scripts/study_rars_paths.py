"""Interchange donor states at every frozen ICL boundary on internal training panels.

    RARS_LAB=study_rars_paths bash scripts/run_rars_lab.sh paths1 4 paths \
        --panel bins1 --evidence bbank1 --args population1 shells1 --source GNCERB:both:dual

Recompute both mixed suffixes from true activations. These extra forward
passes are causal probes of the predictor and never part of the proposed method.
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
from _rars_quota import prior
from study_rars_omission import augment, fit


# ---- Reproduce one frozen suffix, starting at a boundary between blocks
def _advance(v: View, seq: Tensor, j: int, end: int) -> Tensor:
    encoder = v.pred.tf_icl
    for block in encoder.blocks[j:end]:
        seq = block(q=seq, train_size=v.k, rope=encoder.rope)
    return seq


def _finish(v: View, seq: Tensor, j: int) -> Tensor:
    pred = v.pred
    seq = _advance(v, seq, j, len(pred.tf_icl.blocks))
    if pred.norm_first:
        seq = pred.ln(seq)
    return pred.decoder(seq)[0, v.k:, :v.c].float() / v.temperature


def intervene(v: View, change: Tensor) -> dict[str, Tensor]:
    """Exchange the support and query stream separately. Leave the suffix and decoder fixed."""
    off, on = v.forward(), v.forward(change[None])
    outputs = dict(off=off, on=on)
    a, q = v.active, v.h[:, v.k:]
    k = v.k
    with torch.autocast("cuda"):
        baseline = torch.cat((a, q), 1)
        modified = torch.cat(((a.float() + change[None, :k]).to(a.dtype),
                              (q.float() + change[None, k:]).to(q.dtype)), 1)
        depth = len(v.pred.tf_icl.blocks)
        for j in range(depth + 1):
            up = torch.cat((modified[:, :k], baseline[:, k:]), 1)
            down = torch.cat((baseline[:, :k], modified[:, k:]), 1)
            outputs[f"a{j}"] = _finish(v, up, j)
            outputs[f"q{j}"] = _finish(v, down, j)
            if j == depth:
                if not torch.equal(outputs[f"a{j}"], off) or not torch.equal(outputs[f"q{j}"], on):
                    raise RuntimeError("The diagnostic suffix changed native logits")
                break
            baseline = _advance(v, baseline, j, j + 1)
            modified = _advance(v, modified, j, j + 1)
    return outputs


# ---- All label access and measurement are confined to the internal training problem
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep priors, source, real support, code and readout unchanged for every intervention."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    out = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        p = (z - prior(labels, ids, z.size(1))).softmax(1)
        logits = {}
        for v in vs:
            common, contrast, *_ = separate(v, labels[ids], p, m, order)
            offset = prior(v.y, ids, v.c)
            for name, value in intervene(v, .25 * (common + contrast)).items():
                logits.setdefault(name, []).append(value + offset)
        for name, value in logits.items():
            out[f"{source}/only/{name}"] = sum(scores[:, v.mapping] for v, scores in zip(vs, value))
            out[f"{source}/60/{name}"] = soft(vs, value, z[len(ids):], .60)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(paths="study_rars_paths")
    lab.main()
