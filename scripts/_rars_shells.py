"""Read exact ties, radius-one cells and adaptive local mass with honest calibration.

    bash scripts/run_rars_lab.sh shells1 4 shells --panel bins1 --evidence bbank1 \
        --source GNCERB GNCERBD GNCERBH GNCERBV GNCERBS --args population1 both

D is whole-row equality, H all-but-one equality. V is metric radius plus
local class evidence at fixed ranks, S is a combination of the two. The
masked equality test uses an unsigned random fingerprint represented by a
signed 64-bit integer. Its whole-row counts are checked against full keys.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_families import compare, heads
from _rars_lab import RUNS, View
from _rars_latin import encoding
from _rars_map import center, distance, support
from _rars_population import context
from _rars_prune import paired, read
from _rars_refit import match
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._metric import MetricMemory


# ---- Exact full cells and their leave-one-axis neighborhoods
def votes(src: Tensor, q: Tensor, y: Tensor, c: int) -> Tensor:
    """Count the class multiplicities in every source fingerprint cell."""
    n = src.size(1)
    ref = src.sort(1).values.contiguous()
    u = torch.searchsorted(ref, src.contiguous())
    v = torch.searchsorted(ref, q.contiguous())
    eq = ref.gather(1, v.clamp_max(n-1)) == q
    groups = ref.new_zeros(len(src), n*c, dtype=torch.float32)
    groups.scatter_add_(1, u*c+y, torch.ones_like(u, dtype=torch.float32))
    hits = groups.reshape(len(src), n, c).gather(1, v.clamp_max(n-1)[..., None].expand(-1, -1, c))
    return hits*eq[:, :, None]


def cells(x: Tensor, y: Tensor, q: Tensor, c: int) -> dict:
    """Define whole-table and radius-one kernels, regardless of column type."""
    n, d = x.shape
    ref = x.T.contiguous().sort(1).values
    a = torch.searchsorted(ref, x.T.contiguous())
    b = torch.searchsorted(ref, q.T.contiguous())
    b = b.masked_fill(ref.gather(1, b.clamp_max(n-1)) != q.T, n)
    gen = torch.Generator(device=x.device).manual_seed(317)
    codes = torch.randint(2**62, (d, n+1), device=x.device, generator=gen)
    a, b = codes.gather(1, a), codes.gather(1, b)
    u, v = a.sum(0, keepdim=True), b.sum(0, keepdim=True)
    whole = votes(u, v, y, c)[0]
    if not torch.equal(whole, match(x, y, q, c)):
        raise ValueError("Whole-row fingerprint collision")
    neighbors = whole*(1-d)
    width = max(1, 2**22//(c*max(n, len(q))))
    for i in range(0, d, width):
        neighbors += votes(u-a[i:i+width], v-b[i:i+width], y, c).sum(0)
    if (neighbors < whole).any():
        raise ValueError("Invalid cell shell")
    prior = (torch.bincount(y, minlength=c)+1.)/(len(y)+c)
    def features(w: Tensor) -> Tensor:
        return center(torch.stack((w/(1.+w.sum(1, keepdim=True)), (w/prior+1.).log(),
                                   (w+.05/c).log()), 2))
    return {"D": features(whole), "H": torch.cat((features(whole), features(neighbors)), 2)}


# ---- Equal rank rather than equal distance
def local(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int) -> Tensor:
    """Compress the nearest 64 neighbors into local density contrasts at several ranks."""
    mapping = SupportMap.fit(x, "hybrid")
    mem = MetricMemory.fit(mapping.apply(x), y, c, seed, steps=16)
    scale = mem.precision.float().clamp_min(1.e-8).sqrt()
    a = mem.bank*scale
    b = ((mapping.apply(q).float()-mem.mean)/mem.scale).clamp(-6., 6.)*scale
    gen = torch.Generator(device=x.device).manual_seed(411)
    subset = torch.randperm(len(a), generator=gen, device=x.device)[:24576]
    bank, ref = a[subset], y[subset]
    outputs = []
    base = (torch.bincount(ref, minlength=c)+1.)/(len(ref)+c)
    for piece in b.split(512):
        dist = distance(piece, bank)
        val, ids = dist.topk(min(64, len(bank)), largest=False)
        cls = ref[ids]
        masses = []
        for rank in (1, 4, 16, 64):
            part = cls[:, :rank]
            total = val.new_zeros(len(piece), c).scatter_add_(1, part, torch.ones_like(val[:, :rank]))
            masses.append((total+base).log())
        for power in (1., 2.):
            relative = (val[:, :1]+1.e-5)/(val+1.e-5)
            vote = val.new_zeros(len(piece), c).scatter_add_(1, cls, relative.pow(power))
            masses.append((vote+base).log())
        nearest = val[:, -1:].expand(-1, c).clone().scatter_reduce_(1, cls, val, reduce="amin")
        masses.append(-(nearest+1.e-5).log())
        outputs.append(center(torch.stack(masses, 2)))
    return torch.cat(outputs)


def extract(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int) -> dict:
    """Compute both observations on one protected reference population."""
    obs = cells(x, y, q, c)
    obs["V"] = local(x, y, q, c, seed)
    return obs


def observations(data: dict) -> tuple:
    """Preserve the partition identities of the other observations."""
    x, u, q, c, _, _, _, y, ids = support(data)
    seed = data["meta"]["seed"]
    a = extract(x, u, q, c, seed)
    whole = extract(data["x"], y, q[len(ids):], c, seed)
    gen = torch.Generator(device=x.device).manual_seed(seed+707)
    folds = torch.randperm(len(x), device=x.device, generator=gen).tensor_split(3)
    b = {key: w.new_empty(len(x), c, w.size(2)) for key, w in a.items()}
    for j, dst in enumerate(folds):
        tr = torch.cat([r for i, r in enumerate(folds) if i!=j])
        for key, value in extract(x[tr], u[tr], x[dst], c, seed).items():
            b[key][dst] = value
    return a, b, whole


# ---- Fixed-weight comparisons
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Add to the common calibrated likelihood; do not revise only the treatment."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    base = heads(vs, ids)
    extra = observations(data)
    torch.save(dict(observations=extra, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    for current, stats in zip((a, b, n), extra):
        current.update(stats)
        current["S"] = torch.cat((current["V"], current["H"]), 2)
    out = {}
    for name in args.source:
        z, parts = paired(y, u, order, *read(a, b, n, name, args.args[1]))
        for tag, val in compare(vs, labels, ids, z, parts, order, base).items():
            out[name+"/"+tag] = val
    return out
