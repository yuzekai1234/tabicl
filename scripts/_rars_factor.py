"""RARS latent evidence tests. Factor a class-mass tensor before supervised readout.

    bash scripts/run_rars_lab.sh fac1 12 factor --source GNCEL
    bash scripts/run_rars_lab.sh fac2 12 factor --source GNCB --panel panel02 --evidence bank2

The coordinates of the profile are constructed from U only. The same complete
tensor is exposed to a supervised late calibration in both arms of every pair.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_accum import _boxes
from _rars_counter2 import render, write
from _rars_energy import terms
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_probe import inputs
from _rars_tune import calibrate


# ---- Single family of mass estimates
def profiles(data: dict, source: str) -> tuple:
    """Return the features and calibration permutation, withholding receivers' own labels."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    fields = terms(x, y, q, c, data["meta"]["seed"], set(source))
    if set(source) & set("BFX"):
        fields.update(_boxes(x, y, q, c))
    t = torch.cat([fields[s] for s in source], -1)
    return t, labels[ids], torch.bincount(y, minlength=c), order


def fitted(args: argparse.Namespace, idx: int, data: dict) -> tuple:
    """Load one private tensor for multiple interventions, checking its A ordering."""
    if len(args.source) != 1:
        raise ValueError("One field only")
    key = args.source[0]
    path = RUNS / (key if key.startswith("fac") else args.name) / f"{idx}.pt"
    if key.startswith("fac"):
        r = torch.load(path, map_location="cuda", weights_only=True)
        if any(r[key] != data["meta"][key] for key in ("assigned", "key")):
            raise ValueError("Unpaired rows")
        return r["t"], r["y"], r["counts"], r["order"], r["z"]
    t, y, counts, order = profiles(data, key)
    z = calibrate(t, y, counts, order, adjustment="norm")
    torch.save(dict(t=t, y=y, counts=counts, order=order, z=z, key=data["meta"]["key"],
                    assigned=data["meta"]["assigned"]), path)
    return t, y, counts, order, z


# ---- No holdout or query outcome is used to orient these factors
def coordinates(t: Tensor, k: int, counts: Tensor) -> dict:
    """Use the spectrum on A, omitting the most correlated mode as a residual control."""
    scale = t[:k].var(0).mean(0).sqrt().clamp_min(.1)
    raw = (t - t[:k].mean(0)) / scale
    ratio = (raw + (counts.float()+1.).log()[:, None]).softmax(1)
    ratio -= ratio[:k].mean(0)
    design = raw.clamp(-4., 4.)
    out = {}
    for label, x in (("raw", design), ("prob", ratio)):
        t0 = x[:k].flatten(0, 1)
        gram = t0.double().T @ t0.double()
        _, basis = torch.linalg.eigh(gram)
        basis = basis.flip(1)[:, :min(8, t.shape[2])].float()
        orient = torch.sign(basis.sum(0))
        principal = x @ (basis * orient)
        out[label] = principal
        out[label + "_rest"] = principal[..., 1:]
        out[label + "_main"] = principal[..., :1]
    return out


def directions(v: View, basis: Tensor, terms: Tensor) -> Tensor:
    """Tie the leading factor to the value dictionary; allocate other factors separate axes."""
    d = basis.shape[1]
    c, m = terms.shape[1:]
    dictionary = torch.stack([basis[v.mapping].roll(i*137, dims=-1) for i in range(m)], 1)
    return terms.flatten(1) @ dictionary.reshape(c*m, d)


def normalize(delta: Tensor, k: int, norm: Tensor) -> Tensor:
    """Match mean square energy on A only."""
    ratio = norm / delta[:k].norm().clamp_min(.01)
    return delta * ratio


def forward(v: View, y: Tensor, z: Tensor, stats: dict) -> dict:
    """Use the same row states, mapping and native output temperature."""
    target = v.mapping[y]
    book = render(v, target, "center")
    p = v.project(z.softmax(1))
    common = .75 * write(book, p, target)[0]
    norm = common[:v.k].norm()
    out = {"value": v.forward(common[None])}
    for label, obs in stats.items():
        msg = normalize(directions(v, book, obs), v.k, norm)
        out[label] = v.forward(msg[None])
        out[label + "_half"] = v.forward(.5*msg[None])
        if label.endswith("_main"):
            continue
        out[label + "_add"] = v.forward((common + .5*msg)[None])
        out[label + "_mix"] = v.forward((.5*common + .5*msg)[None])
    return out


# ---- Fixed late benchmarks
def paired(raw: Tensor, edited: dict, z: Tensor, peer: Tensor | None) -> dict:
    """Always include the full supervised decision surface in the direct comparison."""
    out = {"alone": z}
    for name, deep in {"off": raw, **edited}.items():
        out[f"write/{name}"] = deep
        out[f"equal/{name}"] = .5 * (deep + z)
        out[f"third/{name}"] = (2*deep + z) / 3.
        if peer is not None:
            out[f"joint/{name}"] = .5*deep + .25*(peer + z)
            out[f"external/{name}"] = .5*(deep + peer)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Evaluate native response to the uncollapsed evidence and to its principal residuals."""
    t, y, counts, _, z = fitted(args, idx, data)
    fields = coordinates(t, len(y), counts)
    out = Counter()
    for v in vs:
        for label, score in forward(v, y, z, fields).items():
            out[label] += score[:, v.mapping]
    peer = inputs(args, idx, data)["joint"][len(y):]
    return paired(raw, out, z[len(y):], peer)
