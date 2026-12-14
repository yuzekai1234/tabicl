"""Hold the banks and the K labels fixed while returning R to the shallow fit.

The R-calibrated branches are diagnostics only: they simulate keeping the
initial estimator coefficients while upgrading the geometry or leaf
features at prediction time. Never fit a coefficient on Q.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_crossfit import Geometry, _calibrate
from _selective_fold_bank import FoldBank, SCALES, WIDTHS
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_distinct import LeafMemory
from tabicl._model._anchor_leaf import replay
from tabicl._model._anchor_posterior import OmittedPrior


# ---- Factorial design for validation reuse
RULES = ("original", *(f"{a}{b}{c}" for a in ("v", "u") for b in ("v", "r", "u") for c in ("r", "k")))


def _original(prior: OmittedPrior, design: Tensor, tree: LeafMemory, count: Tensor, labels: Tensor) -> Tensor:
    """Apply fixed R coefficients to a supplied set of label features."""
    k = len(labels)
    names = ("deep", *(f"pool{s}" for s in SCALES), *(f"pair{s}" for s in WIDTHS), "exact1", "exact16",
             *(f"tree{j}" for j in range(len(tree.complete.stages))))
    if names != prior.reader.names:
        raise ValueError(f"Inconsistent retrieval layout: {names} vs {prior.reader.names}")
    total = count + torch.bincount(labels.long(), minlength=len(count))
    offset = (total + 1.).expand(len(design), -1).clone()
    offset[:k] -= F.one_hot(labels.long(), len(count))
    return torch.cat((_center(offset.log())[..., None], design), 2) @ prior.reader.weights


@torch.no_grad()
def variants(
    prior: OmittedPrior, geo: Geometry, target: Tensor, labels: Tensor, shift: Tensor,
) -> Iterator[tuple[str, Tensor, Tensor]]:
    """Cross geometry fit, tree trajectory and calibration split under the same K."""
    g, ids = geo.calibration, prior.fit_ids
    x, y, k, c = g.x, g.y, len(labels), g.memory.classes
    original = Geometry.fit(x[ids], y[ids], c, geo.seed, "none")
    original.calibration = replace(original.calibration, x=x, y=y)
    updated = LeafMemory(replay(prior.tree.complete, x, y, 3., .3, stable=True), None)
    total = torch.bincount(y.long(), minlength=c)
    rows = torch.arange(len(target), device=x.device)
    active, query = rows[:k], rows[k:]
    gen = torch.Generator(device=x.device).manual_seed(geo.seed + 143)
    first, second = torch.randperm(k, generator=gen, device=x.device).tensor_split(2)
    leaves = {key: (tree, FoldBank._tree(replace(geo, tree=tree), target)) for key, tree in (
        ("v", prior.tree), ("r", updated), ("u", geo.tree),
    )}
    for a, geometry in (("v", original), ("u", geo)):
        bank = FoldBank.build(replace(geometry, tree=None), target[:k], labels)
        common = torch.cat((bank.training(active[:0]), bank.predict(target[k:])))
        pieces = [(source, held, bank.training(held)) for source, held in ((first, second), (second, first))]
        for b, (tree, data) in leaves.items():
            features = torch.cat((common, data), 2)
            fixed = _original(prior, features, tree, total, labels)
            yield f"{a}{b}r", fixed, fixed[k:] + shift
            scores = torch.empty_like(fixed)
            scores[k:] = _calibrate(features, labels, total, active, query)
            for source, held, design in pieces:
                masked = torch.cat((design, data[:k]), 2)
                scores[held] = _calibrate(masked, labels, total, source, held)
            yield f"{a}{b}k", scores, scores[k:]
