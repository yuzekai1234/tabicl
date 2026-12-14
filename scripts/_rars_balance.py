"""Use a single prior change of measure before and after value-space writeback.

    bash scripts/run_rars_lab.sh bal1 8 balance --source GNCELB --args J T --panel half1 --evidence hbank1
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_consensus import single
from _rars_counter2 import render
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import old
from _rars_transfer import evidence


# ---- Resolve a case-control sample on one common label space
def signal(source: str, args: argparse.Namespace, idx: int, data: dict, bank: dict, v: View) -> Tensor:
    """Never reuse a calibration if a context or its label map has changed."""
    if source in data:
        if data["key"] != data["meta"]["key"] or data["assigned"] != data["meta"]["assigned"]:
            raise ValueError("ID mismatch")
        return data[source]
    return evidence(source, args, idx, data, bank, 0, v)[0]


def polarization(v: View, y: Tensor, z: Tensor, t: Tensor, shift: Tensor, total: Tensor) -> dict:
    """Compare three coherent posteriors and the uncorrected reference."""
    key = v.mapping[y]
    book = render(v, key, "center")
    active = F.one_hot(key, v.c).float().mean(0)
    pop = v.project(total[None])
    out = {}
    for tag, adjustment, freq in (("naive", 0., active), ("pop", 0., pop),
                                  ("case", -1., active), ("mid", -.5, .5*(active + pop))):
        a, b = [v.project((x + adjustment*shift).softmax(1)) for x in (z, t)]
        mu = ((a+b)*.5-freq) @ book
        cross = (a-b) @ book.roll(137, dims=1)
        out[tag + "_mean"] = v.forward(.5*mu[None])
        out[tag + "_dc"] = v.forward(.5*(mu+cross)[None])
    return out


def mixture(coded: bool, prior: Tensor, deep: dict, raw: Tensor, avg: Tensor) -> dict:
    """Measure each label correction independently. Upper bounds do not choose test weights."""
    out = {"alone": avg}
    for label, z in {"off": raw, **deep}.items():
        corrected = z + prior
        out["only/" + label] = corrected
        out["half/" + label] = corrected.lerp(avg, .5)
        out["two/" + label] = corrected.lerp(avg, 2./3.)
        out["wide/" + label] = corrected.lerp(avg, .75 if coded else .5)
        if label == "off" or label in ("case_dc", "case_mean", "naive_dc"):
            for weight in (0., .5, 1.5):
                out[f"corr{weight}/{label}"] = (z + weight*prior).lerp(avg, .5)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Separate class sampling gain, prior correction, value transfer and late readout."""
    bank = inputs(args, idx, data)
    ref = old(vs, data, bank, raw)
    out = {key: ref[key] for key in ("oldprior", "v2", "v2late", "oldwrite")}
    label, ids = data["labels"], data["ids"]
    y = label[ids]
    c = data["meta"]["c"]
    unit = prior(label, ids, c)
    total = torch.bincount(label, minlength=c).float() / len(label)
    for source in args.source:
        z = signal(source, args, idx, data, bank, vs[0])
        for peer in args.args:
            t = single(bank, peer, len(y))
            scores = Counter()
            for v in vs:
                for name, result in polarization(v, y, z, t, unit, total).items():
                    scores[name] += result[:, v.mapping]
            avg = .5*(z[len(y):] + t[len(y):])
            pred = mixture(len(vs)>1, ref["oldprior"] - raw, scores, raw, avg)
            out.update({source + "/" + peer + "/" + k: val for k, val in pred.items()})
    return out
