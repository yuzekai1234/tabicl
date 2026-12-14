"""Nested U reads at fixed K, N, class margins and neural states.

Use through study_selective_coverage.py. Each ablation builds a reader using
the given fraction of U. Full-table preprocessing, class counts, calibration
folds and support identities remain fixed. No test labels are arguments.
"""

from __future__ import annotations

from collections.abc import Iterator, Callable

import torch
from torch import Tensor

from _selective_omitted import OmittedIndex
from tabicl._model._anchor_fold import FoldGeometry, FoldBank, FoldReadout
from tabicl._model._anchor_posterior import RowMessage


# ---- Fixed costs and nested class-stratified thinning
FRACTIONS = {"eighth": 8, "quarter": 4, "half": 2, "full": 1}
READERS = ("complete", "union")


def _sources(y: Tensor, seed: int) -> Iterator[tuple[str, Tensor, Tensor]]:
    if y.ndim != 1 or len(y) < 2048:
        raise ValueError("Each retained bank must have at least 256 training examples")
    gen = torch.Generator(device=y.device).manual_seed(seed + 4721)
    perm = torch.randperm(len(y), generator=gen, device=y.device)
    ordered = perm[torch.argsort(y[perm], stable=True)]
    # Consistent phase across divisors, random within each class.
    phase = int(torch.randint(8, (1,), generator=gen, device=y.device))
    for name, den in FRACTIONS.items():
        ids = ordered[phase % den::den].sort().values
        yield name, ids, y[ids]
    order = torch.randperm(len(y), device=y.device, generator=gen)
    yield "null", torch.arange(len(y), device=y.device), y[order]


def _fit(
    labels: Tensor, full_mass: Tensor, seed: int, features: Callable, query: Tensor,
) -> RowMessage:
    k, c = len(labels), len(full_mass)
    rng = torch.Generator(device=labels.device).manual_seed(seed + 143)
    order = torch.randperm(k, generator=rng, device=labels.device)
    first, second = order.tensor_split(2)
    scores = query.new_empty(k + len(query), c)
    for source, held in ((first, second), (second, first)):
        batch = features(held)
        reader = FoldReadout.fit(batch[source], labels[source], full_mass, k)
        scores[held] = reader.apply(batch[held])
    final = FoldReadout.fit(features(order[:0]), labels, full_mass, k)
    scores[k:] = final.apply(query)
    return RowMessage(scores, k, .5, fold_order=order)


# ---- Two address populations, one training-side index and one neural K
@torch.no_grad()
def _read(
    x: Tensor,
    y: Tensor,
    full_mass: Tensor,
    seed: int,
    a: Tensor,
    labels: Tensor,
    q: Tensor,
    steps: int,
) -> dict[str, RowMessage]:
    c = len(full_mass)
    if (y.shape != (len(x),) or labels.shape != (len(a),) or not len(q)
            or len(a) < 2 or len(x) < 256 or c < 2 or len(x) > full_mass.sum()):
        raise ValueError("Invalid coverage trial")
    geo = FoldGeometry.fit(x, y, c, seed, "wide", steps, False)
    direct = OmittedIndex.compile(geo)
    training = direct.read(a)
    complete = _fit(labels, full_mass, seed, lambda held: training, direct.read(q))
    bank = FoldBank.build(geo, a, labels)
    extra = direct.base.sorted.evidence
    if extra is None:
        raise ValueError("The union control requires the same class moments and exact key dictionary")
    evidence = extra.read(a)

    def observed(held: Tensor) -> Tensor:
        return torch.cat([bank.training(held), evidence], dim=2)

    union = _fit(labels, full_mass, seed, observed, torch.cat([bank.predict(q), extra.read(q)], 2))
    return dict(complete=complete, union=union)


def _reassign(delta: Tensor, msg: RowMessage, seed: int) -> Tensor:
    """Keep query displacements and the multiset within each K holdout fixed."""
    rng = torch.Generator(device=delta.device).manual_seed(seed + 598)
    out = delta.clone()
    for group in msg.fold_order.tensor_split(2):
        idx = torch.randperm(len(group), generator=rng, device=delta.device)
        out[:, group] = delta[:, group[idx]]
    return out
