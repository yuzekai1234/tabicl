"""Grant the full context a leakage-controlled shallow write on all N supports.

Used by study_selective_dense_reader.py. Four random, disjoint groups are
only for building the shallow features. A neural forward always sees all
N labels jointly. For a row in a given group, its geometry, feature groups
and trees use the complement. Its posterior calibration also excludes the
current half group. Queries are never included in calibration or fitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from tabicl._model._anchor_equality import EqualRows
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl.selective import AnchorClassifier


# ---- Disjoint outer groups by size and seed only
def _partition(n: int, seed: int, device: torch.device) -> tuple[Tensor, ...]:
    if n < 8:
        raise ValueError("Use at least two support rows per group")
    gen = torch.Generator(device=device).manual_seed(seed + 6091)
    return tuple(p.sort().values for p in torch.randperm(n, generator=gen, device=device).tensor_split(4))


@dataclass
class _Block:
    ids: Tensor
    extra: Tensor
    message: RowMessage


@torch.no_grad()
def _build(clf, path, x: Tensor, y: Tensor, seed: int, repeats: bool) -> list[_Block]:
    blocks = []
    n = len(y)
    for i, ids in enumerate(_partition(n, seed, x.device)):
        plan = AnchorPlan(ids, ids[:0], None, "fixed", None)
        model = AnchorClassifier.from_budget(path, len(ids), sample_seed=seed + i, device="cuda:0")
        model._fit_view(clf, "first", x[:n], y, plan)
        # Choose a common channel count using the main estimator's support-only
        # duplicate-key flag. Fit every actual count on the proper complement.
        if not repeats:
            model.repeats_ = None
        elif model.repeats_ is None:
            source = model.groups_
            model.repeats_ = EqualRows.build(source.x, source.y, clf.n_classes_, model.sample_seed)
        target = torch.cat((x[ids], x[n:]))
        channel = model._extra(target)
        message = model._message(target, len(ids))
        blocks.append(_Block(ids, channel[0], message))
    return blocks


# ---- Exactly one row-local message per original position, no voting over deep predictions
def _join(n: int, q: int, parts: list[tuple[Tensor, Tensor]]) -> Tensor:
    """Restore training order, then average the four shallow query estimates."""
    if n < 8 or q < 1 or len(parts) != 4:
        raise ValueError("Expected four disjoint shallow groups and external queries")
    row = torch.cat([ids for ids, _ in parts])
    order = row.argsort()
    if (not torch.equal(row[order], torch.arange(n, device=row.device))
            or any(len(value) != len(ids) + q for ids, value in parts)):
        raise ValueError("Expected exactly one support update and all queries in each group")
    support = torch.cat([value[:-q] for _, value in parts])
    queries = torch.stack([value[-q:] for _, value in parts]).mean(0)
    return torch.cat((support[order], queries))


@torch.no_grad()
def _write(blocks: list[_Block], h: Tensor, n: int) -> Tensor:
    """Map posterior evidence into one common full-context hidden space."""
    if h.ndim != 3 or h.shape[0] != 1 or n >= h.size(1):
        raise ValueError("Expected a single full context")
    changes = []
    for block in blocks:
        local = torch.cat((h[:, block.ids], h[:, n:]), 1)
        changes.append((block.ids, block.message(local)[0]))
    return _join(n, h.size(1) - n, changes)[None]
