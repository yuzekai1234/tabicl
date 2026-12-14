"""Conditional mass profiles and a data-dependent projection dictionary.

    bash scripts/run_rars_lab.sh hist1 12 bins --source N NC GN GNC GNCEL GNCB GNCX GNCF GNCELB
    bash scripts/run_rars_lab.sh hist2 12 bins --source NB NCB NCX NCF NCBL --args norm
"""

from __future__ import annotations

import argparse
from itertools import combinations

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_energy import save_score, terms
from _rars_lab import View
from _rars_map import center, support
from _rars_tune import calibrate


# ---- Learn a low-dimensional conditioning subset in U
def _gain(codes: Tensor, y: Tensor, c: int) -> Tensor:
    n = len(y)
    classes = torch.bincount(y, minlength=c).float()
    base = classes[y] / (n - 1 + c)
    source = torch.ones_like(codes, dtype=torch.float32)
    freq = source.new_zeros((len(codes), n*c)).scatter_add_(1, codes*c + y, source)
    size = freq.view(len(codes), n, c).sum(2).gather(1, codes)
    true = freq.gather(1, codes*c + y)
    log = ((true-1 + 8*base)/(size+7) / base).log()
    return log.mean(1)


def _unique(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    ref = a.sort(1).values.contiguous()
    code = torch.searchsorted(ref, a.contiguous())
    at = torch.searchsorted(ref, b.contiguous())
    missed = ref.gather(1, at.clamp_max(a.shape[1]-1)) != b
    return code, at.masked_fill(missed, a.shape[1])


def _box(x: Tensor, y: Tensor, q: Tensor, c: int, pairs: bool) -> tuple[Tensor, Tensor]:
    """Pick the partition with the best smoothed leave-one-out log score per group."""
    n, d = x.shape
    ref = x.T.contiguous().sort(1).values
    a = torch.searchsorted(ref, x.T.contiguous())
    b = torch.searchsorted(ref, q.T.contiguous())
    missing = ref.gather(1, b.clamp_max(n-1)) != q.T
    if pairs:
        groups = torch.tensor(list(combinations(range(d), 2)), device=x.device, dtype=torch.long).reshape(-1, 2).T
    best, best_train, best_query = None, None, None
    for resolution in (0, 4, 16, 64):
        if resolution:
            ca = a * resolution // n
            cb = (b * resolution // n).clamp_max(resolution - 1)
        else:
            ca, cb = a, b.masked_fill(missing, n)
        if pairs:
            first, second = groups
            ca = ca[first] * (n+1) + ca[second]
            cb = cb[first] * (n+1) + cb[second]
        cx, cq = _unique(ca, cb)
        score = _gain(cx, y, c)
        if best is None:
            best, best_train, best_query = score, cx, cq
        else:
            keep = (score > best)[:, None]
            best_train = torch.where(keep, cx, best_train)
            best_query = torch.where(keep, cq, best_query)
            best = torch.maximum(score, best)
    freq = x.new_zeros((len(best), (n+1)*c))
    freq.scatter_add_(1, best_train*c + y, torch.ones_like(best_train, dtype=x.dtype))
    prior = (torch.bincount(y, minlength=c) + 1.) / (len(y) + c)
    votes = freq.view(len(best), n+1, c).gather(1, best_query[..., None].expand(-1, -1, c))
    return best, center((votes / prior + 8.).log().permute(1, 2, 0))


def _boxes(x: Tensor, y: Tensor, q: Tensor, c: int) -> dict:
    width = max(1, 2**22 // (len(x)*c))
    one = [_box(a, y, b, c, False) for a, b in zip(x.split(width, 1), q.split(width, 1))]
    scores = torch.cat([p[0] for p in one])
    single = torch.cat([p[1] for p in one], -1)
    top = torch.argsort(scores, descending=True, stable=True)[:min(8, len(scores))]
    if len(top) > 1:
        gains, pair = _box(x[:, top], y, q[:, top], c, True)
        second = torch.argsort(gains, descending=True, stable=True)[:min(8, len(gains))]
        pair = pair[..., second]
    else:
        pair = single[..., :0]
    unary = single[..., top]
    return dict(X=unary, B=torch.cat((unary, pair), -1),
                F=torch.cat((unary[..., :4], pair[..., :4]), -1))


def _bins(data: dict, names: list[str], adjustment: str) -> dict:
    x, y, q, c, _, _, perm, labels, ids = support(data)
    keys = set("".join(names))
    tables = terms(x, y, q, c, data["meta"]["seed"], keys)
    if keys & set("XBF"):
        tables.update(_boxes(x, y, q, c))
    # Three alternative widths of the continuous and marginal log-mass descriptors.
    if "N" in tables:
        tables["n"] = tables["N"][..., ::2]
    if "G" in tables:
        tables["g"] = tables["G"][..., 1::2]
    if "C" in tables:
        tables["c"] = tables["C"][..., [1, 3]]
    if "L" in tables:
        tables["l"] = tables["L"][..., [0, 8, 16, 24]] if x.size(1) >= 8 else tables["L"][..., ::x.size(1)]
    if "E" in tables:
        tables["e"] = tables["E"][..., :6]
    counts = torch.bincount(y, minlength=c)
    result = {}
    for name in names:
        field = torch.cat([tables[k] for k in name], -1)
        result[name] = calibrate(field, labels[ids], counts, perm, penalty=24., adjustment=adjustment)
    return result


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compute comparable late averaging and pre-ICL value responses."""
    return save_score(args, data, idx, vs, raw, _bins(data, args.source, args.args[0] if args.args else "norm"))
