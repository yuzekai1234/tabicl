"""Recover population reliability from extra internal U folds, then retain a common class signal.

    bash scripts/run_rars_lab.sh population1 4 population --panel bins1 --evidence bbank1 \
        --source GNCELBR GNCERB GNCRF --args branch1 cycle1

All three disjoint U folds remain in the cheap part of the estimator. No extra
context rows enter the transformer. Reference fits used for Q are never transferred to A.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_bridge import extra
from _rars_cycle import predict
from _rars_families import compare, heads
from _rars_lab import RUNS, View
from _rars_latin import encoding
from _rars_map import center, support
from _rars_probe import inputs
from _rars_rotate_read import extract


# ---- Training-only cache of observations on the measured split
def load_checked(folder: str, data: dict, idx: int) -> dict:
    """Reject any difference in internal partitions or row ordering."""
    saved = torch.load(RUNS / folder / f"{idx}.pt", weights_only=True, map_location="cuda")
    if any(saved[k] != data["meta"][k] for k in ("key", "assigned")):
        raise ValueError("Context mismatch")
    return saved


def recompute(args: argparse.Namespace, data: dict, idx: int) -> tuple:
    """Accumulate moments for the active, held-out and all-support fits."""
    keys = set("".join(args.source))
    u, y, order, a, b, n = extract(data, keys)
    bank = inputs(args, idx, data)
    src, dest = args.args
    branch = load_checked(src, data, idx)
    old = load_checked(dest, data, idx)
    x, _, q, c, *_ = support(data)
    generator = torch.Generator(device=x.device).manual_seed(data["meta"]["seed"]+707)
    folds = torch.randperm(len(u), generator=generator, device=x.device).tensor_split(3)
    et = q.new_empty(len(u), c)
    for i, recv in enumerate(folds):
        keep = torch.cat([part for j, part in enumerate(folds) if i!=j])
        et[recv] = extra(x[keep], u[keep], x[recv], c)
    a["T"] = torch.stack((branch["old"][..., -1], extra(x, u, q, c)), 2)
    b["T"] = torch.stack((old["trees"][..., -1], et), 2)
    n["T"] = torch.stack((branch["last"][len(y):], center(bank["full"][..., 1])), 2)
    # Keep exactly the same U-fold memberships, class order and active IDs for all future controls.
    torch.save(dict(a=a, b=b, n=n, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    return u, y, order, a, b, n


def context(data: dict, name: str, idx: int) -> tuple:
    """Recover the same measurements; these are only private training-split diagnostics."""
    saved = load_checked(name, data, idx)
    _, u, _, _, _, _, order, labels, ids = support(data)
    return u, labels[ids], order, saved["a"], saved["b"], saved["n"]


def select(a: dict, b: dict, n: dict, pattern: str, tree: str) -> list:
    """Align all tensors to the same group list."""
    ind = {"cat": [0], "ext": [1], "both": [0, 1]}[tree]
    return [[t[s] for s in pattern]+[t["T"][:, :, ind]] for t in (a, b, n)]


# ---- Paired evaluation
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Check performance of the stronger independent readout under two decoders."""
    u, y, order, a, b, n = recompute(args, data, idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    base = heads(vs, ids)
    out = {}
    for name in args.source:
        for tree in ("cat", "both", "ext"):
            results = predict(y, u, order, *select(a, b, n, name, tree))
            results["balanced"] = tuple(.5*(p+q) for p, q in zip(results["usual"], results["cycle_old"]))
            results["dual"] = tuple(.5*(p+q) for p, q in zip(results["visible_old"], results["cycle_all"]))
            for fit in ("average", "balanced", "dual", "cycle_all"):
                z, terms = results[fit]
                for tag, score in compare(vs, labels, ids, z, terms, order, base).items():
                    out[f"{name}_{tree}_{fit}/"+tag] = score
    return out
