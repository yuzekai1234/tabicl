"""Leave-one-out estimates of the native evidence readout in the frozen ICL input.

    bash scripts/run_rars_functional.sh qpress press first
    bash scripts/run_rars_unified.sh rp01 4 4 1 study_rars_reg_functional.py --mode press --tag rp01

Reuses the receiver split of the calibrated evidence. Leave-one-out here is
for ridge prediction of the evidence itself. It never predicts evaluation labels.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Support design, including a free intercept and fixed scatter regularization
def leave_one_out(x: Tensor, t: Tensor, penalty: float = 1.) -> tuple[Tensor, Tensor]:
    """Fit centered targets and return deleted-row predictions relative to the original mean."""
    if x.ndim != 2 or t.ndim != 2 or len(t) != len(x) or not len(t) or penalty <= 0.:
        raise ValueError("Invalid receiver design")
    n, d = x.shape
    if n == 1:
        return x.new_zeros((d, t.size(1))), torch.zeros_like(t)
    p = _ridge(x, t, penalty)
    dual = n < d
    gram = x @ x.T if dual else x.T @ x
    rho = (gram.diagonal().sum()/d).clamp_min(1.e-7) * penalty
    gram.diagonal().add_(rho)
    inv = torch.linalg.inv_ex(gram).inverse
    leverage = 1. - rho*inv.diagonal() if dual else ((x @ inv)*x).sum(1)
    complement = (1. - 1./n - leverage).clamp_min(1.e-6)
    b = t - (t - x @ p) / complement[:, None]
    return p, b


def strength(t: Tensor, b: Tensor, mode: str, separate: bool = False) -> Tensor:
    """Constrained least-squares slope or fraction of previously explained variance."""
    axes = (0,) if separate else (0, 1)
    if mode == "skill":
        gain = 1. - (t-b).square().sum(axes)/t.square().sum(axes).clamp_min(1.e-12)
        gain = torch.where(t.square().sum(axes) > 1.e-12, gain, 0.)
    elif mode == "slope":
        gain = (t*b).sum(axes)/b.square().sum(axes).clamp_min(1.e-12)
    else:
        raise ValueError(mode)
    return gain.clamp(0., 1.)


# ---- All settings preserve the exact incoming evidence and use one native ICL pass
@torch.no_grad()
def candidates(h: Tensor, field: EvidenceField, lam: float) -> Iterator[tuple[str, Tensor]]:
    """Study the residual expression and the joint inverse independently."""
    h, t, order = h.float(), field.scores.float(), field.order
    k = len(order)
    radius = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
    x = h/radius
    frame = walsh(t.size(1), x.size(1), h.device, SEED)
    results = {}
    for ref, dst in [(a, a) for a in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        center, shift = x[ref].mean(0), t[ref].mean(0)
        u, z = x[ref]-center, t[ref]-shift
        query, target = x[dst]-center, t[dst]-shift
        p, b = leave_one_out(u, z)
        inverse = _inverse(p, frame, lam)

        def put(key: str, value: Tensor) -> None:
            if key not in results:
                results[key] = torch.empty_like(h)
            results[key][dst] = value

        def delta(a: Tensor) -> Tensor:
            return (target - query @ a) @ _inverse(a, frame, lam)

        pure = (target @ frame) / sqrt(lam)
        residual = target - query @ p
        original = residual @ inverse
        put("isometry", pure)
        put("baseline", original)
        for mode in ("slope", "skill"):
            g = strength(z, b, mode)
            put(mode, delta(p*g))
            put(mode+"_residual", (target - query @ (p*g)) @ inverse)
            put(mode+"_inverse", residual @ _inverse(p*g, frame, lam))
            put(mode+"_blend", g*original+(1.-g)*pure)
            put(mode+"_column", delta(p*strength(z, b, mode, True)))
        versions = [(p, b), leave_one_out(u, z, .125), leave_one_out(u, z, 8.),
                    (torch.zeros_like(p), torch.zeros_like(b))]
        loss = torch.stack([(z-v).square().sum(0) for _, v in versions])
        maps = torch.stack([a for a, _ in versions])
        choice = loss.sum(1).argmin().reshape(1)
        picked = maps.index_select(0, choice).squeeze(0)
        put("best_ridge", delta(picked))
        idx = loss.argmin(0)[None, None, :].expand(1, maps.size(1), -1)
        put("column_ridge", delta(maps.gather(0, idx).squeeze(0)))
    factor = STEP * field.confidence * radius
    for key, value in results.items():
        yield key, value*factor
