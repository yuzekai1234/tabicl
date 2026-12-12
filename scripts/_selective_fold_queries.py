"""Match query-side retrieval masks to the active rows' calibration folds.

Run scripts/study_selective_fold_queries.py on A800. Hold K, the original
support labels, U geometry and the tree exactly fixed. Only the shallow
dictionaries and in-context displacements change. Each arm still uses one
deep context. Diagnostics reuse intermediates and cannot estimate speed.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_equality import equality_group
from tabicl._model._anchor_fold import FoldBank, FoldReadout, _neighbors
from tabicl._model._anchor_posterior import Pullback, RowMessage


RULES = ("primary", "half", "match", "opposite", "shared", "midpoint", "fourfold", "fourmatch", "repeat", "repmatch")


# ---- Save the address book built by the production estimator in an isolated process
@contextmanager
def _capture() -> Iterator[list[FoldBank]]:
    saved = []
    build = FoldBank.build

    def record(*args, **kwargs) -> FoldBank:
        bank = build(*args, **kwargs)
        saved.append(bank)
        return bank

    with patch.object(FoldBank, "build", staticmethod(record)):
        yield saved
    if len(saved) != 1:
        raise ValueError("Expected exactly one index")


@dataclass
class _Query:
    x: Tensor
    near: Tensor
    tree: Tensor

    @staticmethod
    def prepare(bank: FoldBank, x: Tensor) -> _Query:
        """Look up the query addresses once even under different label masks."""
        index = bank.index
        near = index.inverted.search(index.mapping.apply(x), 96, 16)
        return _Query(x, near, bank._tree(bank.geometry, x))

    @torch.no_grad()
    def design(self, bank: FoldBank, held: Tensor) -> Tensor:
        """Drop the specified K votes from the neighbors, windows and exact keys."""
        idx, k = bank.index, len(bank.y)
        if (held.ndim != 1 or held.dtype != torch.long or len(held) >= k or len(held.unique()) != len(held)
                or len(held) and (held.min() < 0 or held.max() >= k)):
            raise ValueError("Expected distinct held K positions")
        own = idx.tied.inverse[-k:]
        counts = (idx.tied.full * idx.tied.mass[:, None]).round()
        c = counts.size(1)
        drop = F.one_hot(bank.y[held].long(), c).float()
        counts.index_add_(0, own[held], -drop)
        pools = _neighbors(self.near, held.new_full((len(self.x),), -1), counts.new_zeros(len(self.x), c), counts)
        windows = idx.windows
        uncount = torch.zeros_like(windows.prefix)
        uncount.index_add_(0, bank.left[held] + 1, drop)
        windows = replace(windows, prefix=windows.prefix - uncount.cumsum(0))
        book = idx.book
        # Subtract label mass at the original K locations in the sorted book.
        reverse = torch.empty_like(book.order)
        reverse[book.order] = torch.arange(len(reverse), device=reverse.device)
        undo = torch.zeros_like(book.prefix)
        undo.index_add_(0, reverse[-k:][held] + 1, drop)
        exact = replace(book, prefix=book.prefix - undo.cumsum(0)).counts(self.x)
        return torch.cat((pools, windows.logits(self.x), equality_group(exact, "label")[..., :2], self.tree), 2)


# ---- Refit a projection only on the represented fold, never a query
@dataclass
class _Fold:
    held: Tensor
    projection: Pullback
    active: Tensor
    query: Tensor


@torch.no_grad()
def _folds(
    bank: FoldBank, query: _Query, h: Tensor, order: Tensor, groups: int = 2,
) -> list[_Fold]:
    k = len(bank.x)
    geometry = bank.geometry.calibration
    count = torch.bincount(geometry.y.long(), minlength=bank.index.tied.full.size(1))
    if (len(h) != k + len(query.x) or groups not in (2, 4) or k < 2 * groups
            or not torch.equal(order.sort().values, torch.arange(k, device=h.device))):
        raise ValueError("Expected two or four complete folds")
    result = []
    parts = order.tensor_split(groups)
    for i, held in enumerate(parts):
        source = torch.cat([other for j, other in enumerate(parts) if i != j])
        terms = bank.training(held)
        reader = FoldReadout.fit(terms[source], bank.y[source], count, k)
        active = reader.apply(terms[held])
        new = reader.apply(query.design(bank, held))
        result.append(_Fold(held, Pullback.fit(h[held], active), active, new))
    return result


def _assemble(
    h: Tensor, k: int, gain: float, folds: list[_Fold], scores: Tensor,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Use a fixed K update and isolate alternative ways to map external scores."""
    active = scores.new_empty(k, scores.size(1))
    updates = h.new_empty(k, h.size(1), dtype=torch.float32)
    for fold in folds:
        active[fold.held] = fold.active
        updates[fold.held] = fold.projection.message(h[fold.held], fold.active)
    shared = Pullback.fit(h[:k], active)
    mean = torch.stack([f.query for f in folds]).mean(0)
    out = {
        "base": shared.message(h[k:], scores),
        "shared": shared.message(h[k:], mean),
        "half": torch.stack([f.projection.message(h[k:], scores) for f in folds]).mean(0),
        "match": torch.stack([f.projection.message(h[k:], f.query) for f in folds]).mean(0),
        "opposite": torch.stack([f.projection.message(h[k:], folds[i - 1].query)
                                 for i, f in enumerate(folds)]).mean(0),
    }
    return active, mean, {key: gain * torch.cat((updates, q))[None] for key, q in out.items()}


@torch.no_grad()
def _writes(
    bank: FoldBank, rows: Tensor, x: Tensor, msg: RowMessage, seed: int, diag: dict,
) -> Iterator[tuple[str, Tensor, Tensor]]:
    h, k, g = rows[0], msg.active, msg.gain
    prepared = _Query.prepare(bank, x)
    scores = msg.scores[k:]
    if msg.fold_order is None:
        raise ValueError("A paired reader is required")
    parts = _folds(bank, prepared, h, msg.fold_order)
    z, mean, options = _assemble(h, k, g, parts, scores)
    reference = msg(rows)
    torch.testing.assert_close(z, msg.scores[:k], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(options["base"], reference, atol=1e-6, rtol=1e-6)
    diag.update(
        query_shift=float((scores - mean).norm() / scores.norm().clamp_min(1e-8)),
        write_shift=float((options["match"] - reference).norm() / reference[:, k:].norm().clamp_min(1e-8)),
        mismatch=float((options["match"] - options["opposite"]).norm() / reference[:, k:].norm().clamp_min(1e-8)),
    )
    yield "primary", reference, mean
    for name in ("half", "match", "opposite", "shared"):
        yield name, options[name], mean
    yield "midpoint", .5 * (options["match"] + reference), mean
    four = _folds(bank, prepared, h, msg.fold_order, 4)
    _, avg, choices = _assemble(h, k, g, four, scores)
    yield "fourfold", choices["base"], avg
    yield "fourmatch", choices["match"], avg
    generator = torch.Generator(device=rows.device).manual_seed(seed + 571)
    base, match, avg = [reference], [options["match"]], [mean]
    for _ in range(2):
        order = torch.randperm(k, generator=generator, device=h.device)
        parts = _folds(bank, prepared, h, order)
        _, new, choices = _assemble(h, k, g, parts, scores)
        base.append(choices["base"])
        match.append(choices["match"])
        avg.append(new)
    posterior = torch.stack(avg).mean(0)
    yield "repeat", torch.stack(base).mean(0), posterior
    yield "repmatch", torch.stack(match).mean(0), posterior
