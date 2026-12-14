"""Controls for the interaction between native attributes and evidence.

    bash scripts/run_rars_functional.sh qread readable first
    bash scripts/run_rars_functional.sh qphase phase first

These development modes share the same operators across both tasks. No
fitting uses any queries or support labels. A frozen trajectory is only
needed for the projection controls, not for the row-wise phase transforms.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP, update
from _rars_similarity import Model, Pair, scalar, widened
from _rars_unified import EvidenceField, _inverse, _ridge

FIELDS = ("hidden", "terms", "center", "residual", "delta", "shuffled")
MEASURES = ("mass", "effective_rank", "peak", "columns")
READABLE = ("off", "old", "neg", "zero", "added") + tuple(
    f"{kind}_{name}" for name in FIELDS for kind in ("gram", "fitted", "remain")
)


# ---- Coordinates measured at exactly the same point of the forward pass
def coordinates(h: Tensor, field: EvidenceField) -> Iterator[tuple]:
    """Yield the same fold means, fitted map and innovation as the locked injection."""
    k = len(field.order)
    a = h[:k].float().norm().clamp_min(1.e-6) / sqrt(k)
    x = h.float() / a
    t = field.scores.float()
    for f in [*field.order.tensor_split(2), None]:
        support = f if f is not None else slice(k)
        target = f if f is not None else slice(k, None)
        center, offset = x[support].mean(0), t[support].mean(0)
        p = _ridge(x[support] - center, t[support] - offset)
        raw = t[target] - offset
        diff = raw - (x[target]-center) @ p
        yield target, raw, diff, p, a


def shuffle(x: Tensor, order: Tensor) -> Tensor:
    """Shuffle support rows only within the original receiver fold."""
    gen = torch.Generator(device=x.device).manual_seed(257)
    y = x.clone()
    for part in order.tensor_split(2):
        y[part] = x[part[torch.randperm(len(part), device=x.device, generator=gen)]]
    return y


def compact(x: Tensor, k: int, width: int) -> tuple[Model, Tensor]:
    """Apply a uniform rank ceiling selected by input dimension, with a support-side energy receipt."""
    z = x.float() - x[:k].float().mean(0)
    radius = z[:k].norm()/sqrt(k)
    z = z / radius.clamp_min(1.e-8)
    gram = z[:k].T @ z[:k]
    # Work with a small, symmetric matrix. Double precision stabilizes nearly repeated tiny eigenvalues.
    values, vectors = torch.linalg.eigh(((gram+gram.T)*.5).double())
    values = values.clamp_min(0.)
    total = values.sum().clamp_min(1.e-10)
    mass = values[-width:].sum()/total
    rank = total.square() / values.square().sum().clamp_min(1.e-9)
    cout = min(width, x.size(1))
    if x.size(1) > width:
        z = z @ vectors[:, -width:].float()
    stats = torch.stack((mass, rank, values[-1]/total, mass.new_tensor(float(cout))))
    return Model.fit(z, k), stats


def designs(h: Tensor, field: EvidenceField, d: Tensor) -> tuple[dict[str, Model], Tensor]:
    """Build all six diagnostic scores. D includes the numerical precision of adding the offset."""
    t = field.scores
    k, m = len(field.order), min(32, t.size(1))
    center, r = torch.empty_like(t).float(), torch.empty_like(t).float()
    for dst, raw, diff, _, _ in coordinates(h, field):
        center[dst], r[dst] = raw, diff
    data = (h, t, center, r, d, shuffle(d, field.order))
    models, stats = {}, []
    for name, x in zip(FIELDS, data, strict=True):
        models[name], record = compact(x, k, m)
        stats.append(record)
    return models, torch.stack(stats)


def intervene(name: str, bank: dict[str, Pair], v: Tensor, models: dict[str, Model]) -> Tensor:
    """Represent or remove an identifiable part of the odd query/key response before taking their product."""
    q, k = bank["off"]
    if "diff" not in bank:
        up, down = bank["old"], bank["neg"]
        a, b = (.5*(pa.float()-pb.float()) for pa, pb in zip(up, down, strict=True))
        bank["diff"] = a, b
    a, b = bank["diff"]
    if name in ("zero", "added"):
        return widened(q, k, v, a if name == "added" else torch.zeros_like(a), b)
    kind, feature = name.split("_")
    m = models[feature]
    if kind == "gram":
        if m.z.size(1) > q.size(-1):
            raise ValueError("Matched control requires the same padded width")
        return scalar(q, k, v, m.z, m.slope(a, b))
    if kind == "fitted":
        bank[feature] = m.project(a), m.project(b)
        return widened(q, k, v, *bank[feature])
    if kind == "remain":
        u, w = bank.pop(feature)
        return widened(q, k, v, a-u, b-w)
    raise ValueError(name)


# ---- Single-pass conditional rotation
def rotate(x: Tensor, phase: Tensor) -> Tensor:
    """Orthogonal 2 by 2 rotations preserve the energy of each individual real row."""
    if x.size(1) != 2*phase.size(1) or len(phase) not in (1, len(x)):
        raise ValueError("Incompatible rotation")
    u, v = x[:, ::2], x[:, 1::2]
    c, s = phase.cos(), phase.sin()
    return torch.stack((c*u-s*v, s*u+c*v), dim=-1).flatten(1)


def angles(x: Tensor, k: int, dim: int, seed: int) -> Tensor:
    """Each difference has Gaussian variance equal to squared distance in support RMS units."""
    centered = x.float() - x[:k].float().mean(0)
    radius = centered[:k].norm() / sqrt(k)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    proj = torch.randn(x.size(1), dim//2, device=x.device, dtype=torch.float32, generator=generator)
    return (centered / radius.clamp_min(1.e-6)) @ proj


def candidates(h: Tensor, field: EvidenceField, lam: float) -> Iterator[tuple[str, Tensor]]:
    """Return displacement only. Every transform shares the exact field and original prediction."""
    h = h.float()
    d = update(h, field, lam=lam)
    k, width = len(field.order), h.size(1)
    x = angles(h, k, width, 1331)
    e = angles(field.scores, k, width, 1332)
    other = angles(h, k, width, 1333)
    common = torch.randn(1, width//2, device=h.device, generator=torch.Generator(device=h.device).manual_seed(162))
    w = walsh(field.scores.size(1), width, h.device, SEED)
    v = torch.empty_like(d)
    for indices, _, diff, p, radius in coordinates(h, field):
        aux = diff @ _inverse(p, w, lam, native=False)
        v[indices] = aux * (STEP * field.confidence * radius)
    for label, phase in (("common", common), ("local", x), ("smooth", .5*x), ("narrow", 2.*x),
                         ("repeat", other), ("scramble", shuffle(x, field.order)), ("evidence", e)):
        yield label, rotate(d, phase)
        yield "aux_" + label, d + (rotate(v, phase)-v)
