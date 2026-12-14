"""Test unlabeled copies of the K anchors to estimate the posterior projection.

Use with study_selective_counterfactual.py. Copies see the same cached induced
column statistics as the query, but get no row-local target embedding. They
are never passed into ICL as additional rows. The encoder's shared summary
still depends on the K labels, so this is not a label-blind experiment.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import Pullback, RowMessage


# ---- Referencing a coordinate and changing the carrier are different interventions
RULES = ("paired", "off", "mirrored", "support", "query", "center", "bridge", "half", "replace", "strip")


@torch.no_grad()
def _compose(observed: Tensor, mirror: Tensor, message: RowMessage, bridge: bool) -> Tensor:
    k = message.active
    active = observed[0, :k]
    z = message.scores
    update = torch.zeros_like(observed[0], dtype=torch.float32)
    for fold in message.fold_order.tensor_split(2):
        view = Pullback.fit(mirror[0, fold], z[fold])
        if bridge:
            # Estimate the new posterior residual in the query coordinate
            # system but transport it in the original support coordinates.
            view = replace(view, write=Pullback.fit(active[fold], z[fold]).write)
            x = mirror[0, fold]
        else:
            x = active[fold]
        update[fold] = view.message(x, z[fold])
    full = Pullback.fit(mirror[0], z[:k])
    update[k:] = full.message(observed[0, k:], z[k:])
    return message.gain * update[None]


@torch.no_grad()
def _writes(
    observed: Tensor, mirror: Tensor, message: RowMessage,
) -> Iterator[tuple[str, Tensor, Tensor | None]]:
    k = message.active
    if (observed.ndim != 3 or observed.shape[:2] != (1, len(message.scores))
            or mirror.shape != observed[:, :k].shape or not 2 <= k < observed.size(1) or message.fold_order is None):
        raise ValueError("Need one observed sequence, exactly K counterfactual rows and a folded readout")
    inferred = torch.cat((mirror, observed[:, k:]), 1)
    base, other = replace(message)(observed), replace(message)(inferred)
    yield "paired", observed, base
    yield "off", observed, None
    yield "mirrored", observed, other
    yield "support", observed, torch.cat((other[:, :k], base[:, k:]), 1)
    yield "query", observed, torch.cat((base[:, :k], other[:, k:]), 1)
    yield "center", observed, _compose(observed, mirror, message, False)
    yield "bridge", observed, _compose(observed, mirror, message, True)
    yield "half", observed, (base + other) * .5
    # These two remove the local column target only. ICL still sees all K
    # labels through the native ICL label embedding.
    yield "replace", inferred, other
    yield "strip", inferred, None
