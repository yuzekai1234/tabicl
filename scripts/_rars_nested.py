"""One backoff likelihood for axis, interaction and exact-match evidence.

    bash scripts/run_rars_lab.sh nests1 4 nested --panel bins1 --evidence bbank1 \
        --source GCPR GNCR --args CE

Move from a population frequency through a dyadic partition path. Each finer
cell inherits the previous probability as its prior. Exclude the row at every
level when ranking a partition by its log score. Keep support and query scopes
separate, including for missing values and high-cardinality columns.
"""

from __future__ import annotations

import argparse
from itertools import combinations

import torch
from torch import Tensor

from _rars_accum import _boxes, _unique
from _rars_energy import terms
from _rars_joint_fit import solve
from _rars_lab import View
from _rars_law import evidence
from _rars_map import center, support
from _rars_orbit import paired, path
from _rars_probe import inputs


# ---- Dyadic rank histograms with a terminal exact key
def keys(x: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """Assign all observations with tied feature values to the same cell."""
    n = len(x)
    ref = x.T.contiguous().sort(1).values
    a = torch.searchsorted(ref, x.T.contiguous())
    b = torch.searchsorted(ref, q.T.contiguous())
    missing = ref.gather(1, b.clamp_max(n-1)) != q.T
    b = torch.where(missing, -b-1, b)
    return a, b


def trajectory(
    a: Tensor, b: Tensor, y: Tensor, c: int, prior_mass: float, pairs: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rank singleton and pair cells by out-of-observation log gain under the same prior."""
    n = len(y)
    counts = torch.bincount(y, minlength=c).float()
    unit = counts[y]/(n-1+c)
    base = (counts+1.)/(n+c)
    source, dest = unit, base
    for resolution in (4, 16, 64, 0):
        if resolution:
            left = a*resolution//n
            right = (torch.where(b<0, -b-1, b)*resolution//n).clamp_max(resolution-1)
        else:
            left = a
            right = torch.where(b<0, n, b)
        if pairs is not None:
            i, j = pairs
            left = left[i]*(n+1)+left[j]
            right = right[i]*(n+1)+right[j]
        tr, te = _unique(left, right)
        table = base.new_zeros((len(tr), (n+1)*c))
        addr = tr*c+y
        table.scatter_add_(1, addr, torch.ones_like(tr, dtype=table.dtype))
        true_count = table.gather(1, addr)-1.
        freq = table.view(len(tr), n+1, c)
        size = freq.sum(2).gather(1, tr)-1.
        hits = freq.gather(1, te[..., None].expand(-1, -1, c))
        source = (true_count+prior_mass*source)/(size+prior_mass)
        dest = (hits+prior_mass*dest)/(hits.sum(2, keepdim=True)+prior_mass)
    gain = (source/unit).log().mean(1)
    value = center((dest/base).log().permute(1, 2, 0))
    sharp = (true_count+prior_mass*unit)/(size+prior_mass)
    score = (sharp/unit).log().mean(1)
    exact = center(((hits+prior_mass*base)/base).log().permute(1, 2, 0))
    return gain, value, score, exact


def histogram(x: Tensor, y: Tensor, q: Tensor, c: int, mass: float = 8., limit: int = 8) -> dict:
    """Expose recursion and exact-only signals with matched rankings, then share a single calibrator."""
    a, b = keys(x, q)
    batch = max(1, 2**21//(c*max(len(x), len(q))))
    pieces = [trajectory(u, v, y, c, mass, None) for u, v in zip(a.split(batch), b.split(batch))]
    gain, value, score, exact = [torch.cat(part, -1) for part in zip(*pieces)]
    order = torch.argsort(gain, descending=True, stable=True)[:limit]
    key = torch.argsort(score, descending=True, stable=True)[:limit]
    rec, raw = [value[..., order]], [exact[..., key]]
    if len(order) > 1:
        indices = torch.tensor(list(combinations(range(len(order)), 2)), device=y.device).T.contiguous()
        for ids, parts, j in ((order, rec, 0), (key, raw, 2)):
            items = [trajectory(a[ids], b[ids], y, c, mass, idx) for idx in indices.split(batch, 1)]
            lod = torch.cat([item[j] for item in items])
            v = torch.cat([item[j+1] for item in items], 2)
            parts.append(v[:, :, torch.argsort(lod, descending=True, stable=True)[:limit]])
    return {"H": torch.cat(rec, 2), "X": torch.cat(raw, 2)}


# ---- Ablate the empirical family, hold the supervised kernel and tree fixed
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare the fixed-resolution, exact and recursive families."""
    x, u, q, c, _, _, order, y, ids = support(data)
    bank = inputs(args, idx, data)
    count = torch.bincount(u, minlength=c)
    fields = terms(x, u, q, c, data["meta"]["seed"], set("GNCEL"))
    fields["R"], fields["P"] = path(x, u, q, c, "mixed", .05, .25)
    fields.update(_boxes(x, u, q, c))
    fields.update(histogram(x, u, q, c))
    fields["D"] = histogram(x, u, q, c, 1.)["H"]
    out = {}
    for src in args.args:
        tree = evidence(src, args, idx, data, bank, vs[0])
        for trunk in args.source:
            for axes in ("", "B", "ELB", "H", "D", "HX", "HXL"):
                blocks = [fields[s] for s in trunk+axes]
                z, parts = solve(blocks, y[ids], count, order, tree, .5, 4., 0.)
                for key, val in paired(vs, y, ids, z, parts, order, raw).items():
                    out[trunk+axes+"_"+src.split(".")[-1]+"/"+key] = val
    return out
