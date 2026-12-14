"""Unfreeze which *support data* the read can access, keeping weights and the ICL budget fixed.

    bash scripts/run_rars_lab.sh all1 8 update --panel half1 --evidence hbank1 --source GNCELB --args cut1.CEA cut1.CE
    bash scripts/run_rars_lab.sh exact1 8 duplicates --panel half1 --evidence hbank1 --source GNCELB --args cut1.CEA
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_energy import terms
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_probe import inputs
from _rars_reduce import score
from _rars_tune import calibrate


# ---- U estimates versus expanding the kernel sample at query time
def enlarged(data: dict) -> dict:
    """Change only rotation-invariant fixed-width summaries. Axes chosen on U do not move."""
    u, labels, q, c, _, _, order, y, ids = support(data)
    k = len(ids)
    pop = data["x"].float()
    seed = data["meta"]["seed"]
    first = terms(u, labels, q, c, seed, set("GNCEL"))
    first["B"] = _boxes(u, labels, q, c)["B"]
    revised = terms(pop, y, q[k:], c, seed, set("GNC"))
    design = torch.cat([first[i] for i in "GNCELB"], 2)
    counts = torch.bincount(labels, minlength=c)
    out = {}
    for pattern in ("G", "N", "C", "GNC"):
        deep = torch.cat([revised[i] if i in pattern else first[i][k:] for i in "GNCELB"], 2)
        out[pattern] = calibrate(design, y[ids], counts, order, adjustment="norm", full=deep)
    return out


# ---- Zero-radius conditional mass
def match(x: Tensor, labels: Tensor, query: Tensor, c: int) -> Tensor:
    """Count exact repeats against training keys. No query contributes to the map."""
    def keys(t: Tensor) -> np.ndarray:
        arr = t.detach().float().contiguous().cpu().numpy()
        arr = np.where(arr == 0., np.float32(0.), arr)
        return np.ascontiguousarray(arr).view(np.dtype((np.void, arr.dtype.itemsize*arr.shape[1]))).ravel()
    ref, rows = np.unique(keys(x), return_inverse=True)
    lookup = keys(query)
    index = np.searchsorted(ref, lookup)
    index[index >= len(ref)] = 0
    index[ref[index] != lookup] = len(ref)
    hist = x.new_zeros((len(ref)+1, c))
    hist.index_add_(0, torch.as_tensor(rows.ravel(), device=x.device), F.one_hot(labels, c).float())
    return hist[torch.as_tensor(index, device=x.device)]


def duplicates(data: dict, z: Tensor, t: Tensor) -> dict:
    """Shared Dirichlet pseudo-count correction to the late and hidden channels."""
    u, labels, q, c, _, _, _, y, ids = support(data)
    part = match(u, labels, q[:len(ids)], c)
    full = match(data["x"], y, q[len(ids):], c)
    votes = torch.cat((part, full))
    out = {}
    for mass in (.25, 1., 4.):
        def smooth(logits: Tensor) -> Tensor:
            return ((votes / mass + logits.softmax(1)).clamp_min(1.e-14)).log()
        out[f"exact{mass}"] = (smooth(z), smooth(t))
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Pair each proposed full-support evidence with an equally strong direct control."""
    bank = inputs(args, idx, data)
    z = signal(args.source[0], args, idx, data, bank, vs[0])
    archive = {}
    if args.mode == "update":
        archive = enlarged(data)
        torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
                   RUNS / args.name / f"{idx}.pt")
    out = {}
    for source in args.args:
        t = signal(source, args, idx, data, bank, vs[0])
        options = {"base": (z, t)}
        if args.mode == "update":
            for key, variant in archive.items():
                options[key] = (variant, t)
            options["mix"] = ((z+archive["GNC"])*.5, t)
        else:
            options.update(duplicates(data, z, t))
        for key, (left, right) in options.items():
            for label, pred in score(vs, data, raw, left, right).items():
                out[f"{source}/{key}/{label}"] = pred
    return out
