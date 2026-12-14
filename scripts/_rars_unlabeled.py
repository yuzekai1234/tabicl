"""Hold the support-to-inducer messages fixed and remove the direct per-row label.

    bash scripts/run_rars_unlabeled.sh qself first
    bash scripts/run_rars_unified.sh rself1 4 4 1 study_rars_reg_unlabeled.py --tag rself1
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Iterator

import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_unified import EvidenceField
from _selective_neural_flops import CELL_LIMIT, NAMES, NeuralSpec, ShapeTrace
from tabicl._model._tiled_context import tiled_rows


# ---- Only the second use of the K already selected rows is additional matrix work
MAIN = ("paired", "queries", "support")
MODES = ("old", *MAIN, "mid", "center", "shuffle", "permute", "direction", "length")


def added(spec: NeuralSpec, k: int, width: int, cell_limit: int = CELL_LIMIT) -> dict[str, int]:
    """Count K in the cached mode without regenerating a single inducing vector."""
    if min(k, width, cell_limit) < 1:
        raise ValueError("Positive dimensions required")
    g = spec.groups(width)
    r = g+spec.cls
    levels = math.ceil(g/max(1, cell_limit//k))
    batches = math.ceil(k/max(1, cell_limit//r))
    ledger = Counter({name: 0 for name in NAMES})
    ledger["col_stem"] = k*g*spec.stem
    for m, _, send in spec.col:
        ledger.update({"col_"+op: v for op, v in send.costs(g, k, m, levels).items()})
    for i, layer in enumerate(spec.row):
        target = spec.cls if i+1 == len(spec.row) else r
        ledger.update({"row_"+op: v for op, v in layer.costs(k, target, r, batches).items()})
    return dict(ledger)


@torch.no_grad()
def paired_input(
    model: torch.nn.Module, config, x: Tensor, y: Tensor, precision: str, cell_limit: int = CELL_LIMIT,
) -> tuple[Tensor, Tensor, dict]:
    """Return the unmodified native state and the K unlabelled read-backs without calling the ICL stack."""
    k = len(y)
    if x.ndim != 2 or y.ndim != 1 or len(x) <= k:
        raise ValueError("Invalid context")
    cache = []
    h = tiled_rows(model, x[None], y[None], config, precision, cell_limit, column_cache=cache)
    spec = NeuralSpec.read(model)
    with ShapeTrace(model).capture() as trace:
        neutral = tiled_rows(model, x[None, :k], y[None, :0], config, precision, cell_limit, column_cache=cache)
    bill = added(spec, k, x.size(1), cell_limit)
    trace.verify(bill)
    if neutral.shape != h[:, :k].shape or not torch.isfinite(neutral).all():
        raise ValueError("Invalid counterfactual")
    return h, neutral[0], bill


# ---- A third family of interventions: vary the estimator of D, never the base point H
def _direction(x: Tensor, other: Tensor) -> Tensor:
    norm = x.norm(dim=1, keepdim=True)
    scaled = x*(other.norm(dim=1, keepdim=True)/norm.clamp_min(1.e-20))
    return torch.where(norm > 1.e-20, scaled, other)


def candidates(
    hidden: Tensor, neutral: Tensor, field: EvidenceField, lam: float,
) -> Iterator[tuple[str, Tensor]]:
    """Run the same inverse in two coordinate charts with the same evidence."""
    k = len(field.order)
    h, un = hidden.float(), neutral.float()
    a = h[:k]
    if a.shape != un.shape or not torch.isfinite(un).all():
        raise ValueError("Unexpected support")
    unit = a.norm().clamp_min(1.e-6)

    def counterfactual(base: Tensor) -> Tensor:
        changed = torch.cat((base, h[k:]))
        d = recipe.update(changed, field, lam=lam)
        return d*(unit/base.norm().clamp_min(1.e-6))

    old = recipe.update(hidden, field, lam=lam)
    paired = counterfactual(un)
    yield "old", old
    yield "paired", paired
    yield "queries", torch.cat((old[:k], paired[k:]))
    yield "support", torch.cat((paired[:k], old[k:]))
    yield "mid", counterfactual(a.lerp(un, .5))
    delta = un-a
    center, shuffle, permute = (torch.empty_like(a) for _ in range(3))
    rng = torch.Generator(device=h.device).manual_seed(47031)
    for fold in field.order.tensor_split(2):
        perm = fold[torch.randperm(len(fold), generator=rng, device=h.device)]
        center[fold] = a[fold]+delta[fold].mean(0)
        shuffle[fold] = a[fold]+delta[perm]
        permute[fold] = un[perm]
    yield "center", counterfactual(center)
    yield "shuffle", counterfactual(shuffle)
    yield "permute", counterfactual(permute)
    yield "direction", _direction(paired, old)
    yield "length", _direction(old, paired)
