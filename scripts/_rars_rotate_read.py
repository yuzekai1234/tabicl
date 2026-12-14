"""Can reliability estimated inside U reduce the bias of selected anchors?

    bash scripts/run_rars_lab.sh expand1 4 rotate_read --panel half1 --evidence hbank1 --source GNCELBR GNCRF \
        --args cut1.CEA tree1.last

One outer prediction task contains U, A and Q. Each row in U receives moments
from the other parts of U. Rows in A receive moments from U. Never use the
responses of a held-out A fold for its own moment or calibration fit.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_energy import terms
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_probe import inputs
from _rars_tangent_kernel import _kernel, measure
from _rars_tune import calibrate
from tabicl._model._anchor_fold import FoldReadout


# ---- Omitted cross-estimates and final read
def observations(x: Tensor, y: Tensor, dst: Tensor, c: int, seed: int, keys: set) -> dict:
    """One ordered collection of likelihood-ratio coordinates."""
    fields = terms(x, y, dst, c, seed, keys)
    if keys & set("BF"):
        fields.update(_boxes(x, y, dst, c))
    if "R" in keys:
        fields.update(_kernel(x, y, dst, c, "hybrid"))
    return {s: fields[s] for s in keys}


def extract(data: dict, keys: set, nfold: int = 3) -> tuple:
    """Build comparable A-protected and U-protected empirical moments."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    k = len(ids)
    seed = data["meta"]["seed"]
    policy = dict(c=c, seed=seed, keys=keys)
    observed = observations(x, y, q, **policy)
    a = observations(data["x"].float(), labels, q[k:], **policy)
    rng = torch.Generator(device=x.device).manual_seed(seed+707)
    splits = torch.randperm(len(y), generator=rng, device=x.device).tensor_split(nfold)
    out = {s: observed[s].new_empty((len(y), c, observed[s].size(2))) for s in keys}
    for i, held in enumerate(splits):
        tr = torch.cat([v for j, v in enumerate(splits) if j != i])
        parts = observations(x[tr], y[tr], x[held], **policy)
        for s, val in parts.items():
            out[s][held] = val
    return y, labels[ids], order, observed, out, a


def fit(
    matrix: Tensor, labels: Tensor, total: Tensor, query: Tensor, penalty: float,
) -> Tensor:
    """Match the target sampling prior, preserving a class-symmetric calibration."""
    scale = matrix.var(0).mean(0).sqrt().clamp_min(.1)
    est = FoldReadout.fit(matrix/scale, labels, total-torch.bincount(labels, minlength=len(total)), len(labels), penalty)
    return est.apply(query/scale)


def estimates(
    u: Tensor, y: Tensor, order: Tensor, ta: Tensor, tu: Tensor, tn: Tensor,
) -> dict:
    """Constrain all predictions of support rows; choose a calibration population for Q."""
    k, c = len(y), ta.size(1)
    counts = torch.bincount(u, minlength=c)
    total = counts + torch.bincount(y, minlength=c)
    # No A score can use a label from its own receiving half.
    base = calibrate(ta, y, counts, order, adjustment="norm")
    refit = fit(ta[:k], y, total, tn, 24.)
    out = {"base": base, "refit": torch.cat((base[:k], refit))}
    a, b = order.tensor_split(2)
    for penalty in (24., 72.):
        src = fit(tu, u, counts, ta, penalty)
        fused = torch.empty_like(ta[..., 0])
        for tr, held in ((a, b), (b, a)):
            cnt = counts + torch.bincount(y[tr], minlength=c)*(k/len(tr))
            fused[held] = fit(torch.cat((tu, ta[tr])), torch.cat((u, y[tr])), cnt, ta[held], penalty)
        query = torch.cat((ta[k:], tn))
        fit_q = fit(torch.cat((tu, ta[:k])), torch.cat((u, y)), total, query, penalty)
        first, final = fit_q.chunk(2)
        alternate = torch.cat((fused[:k], first))
        full = torch.cat((fused[:k], final))
        key = str(int(penalty))
        out.update({"all"+key: alternate, "full"+key: full, "omit"+key: src,
                    "blend"+key: .5*(base+full), "pure"+key: torch.cat((src[:k], first))})
    return out


# ---- Comparison using matched late evidence and log-consensus write
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep the same frozen model and active set for every scoring rule."""
    bank = inputs(args, idx, data)
    u, y, order, observed, extra, whole = extract(data, set("".join(args.source)))
    outputs, cache = {}, {}
    peer = {name: signal(name, args, idx, data, bank, vs[0]) for name in args.args}
    for pattern in args.source:
        a, b, n = [torch.cat([group[s] for s in pattern], 2) for group in (observed, extra, whole)]
        for name, z in estimates(u, y, order, a, b, n).items():
            tag = pattern+"_"+name
            cache[tag] = z
            outputs[tag+"/alone"] = z[len(y):]
            for which, t in peer.items():
                for key, pred in measure(vs, data, raw, z, t).items():
                    if key.startswith(("fit/", "mid/")):
                        outputs[f"{tag}/{which}/{key}"] = pred
    torch.save(dict(**cache, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    return outputs
