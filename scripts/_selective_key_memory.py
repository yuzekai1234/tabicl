"""Exact univariate and bivariate posterior features over unselected observations.

Used by study_selective_key_memory.py. Unlike nearest-neighbor distances,
these features ignore the numeric order of categories. No undisclosed query
or active labels enter any of the additional dictionaries. Each address is
lossless for the two selected float32 values, after the table transform.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_fold import FoldBank, FoldReadout
from tabicl._model._anchor_posterior import RowMessage


# ---- Per-column leave-one-out score in U
PSEUDO = 16.
MAX_AXES = 6


def _counts(code: Tensor, onehot: Tensor) -> Tensor:
    b, n = code.shape
    c = onehot.size(1)
    counts = onehot.new_zeros(b, n, c)
    counts.scatter_add_(1, code[..., None].expand(-1, -1, c), onehot[None].expand(b, -1, -1))
    return counts


def _position(values: Tensor, query: Tensor) -> Tensor:
    """Left rank in sorted U, or length(U) for values not in U."""
    n = values.size(1)
    idx = torch.searchsorted(values, query.contiguous())
    match = values.gather(1, idx.clamp_max(n - 1)) == query
    return torch.where(match, idx, n)


def _screen(x: Tensor, onehot: Tensor) -> Tensor:
    """Leave each U observation out of its cell and its global prior."""
    n, d = x.shape
    c = onehot.size(1)
    global_counts = onehot.sum(0)
    prior = (global_counts - onehot + 1.) / (n - 1 + c)
    own_prior = (onehot * prior).sum(1)
    target = onehot.argmax(1)
    gains = []
    batch = max(1, min(d, 8_000_000 // (n * c)))
    for block in x.T.split(batch):
        values = torch.sort(block, 1).values.contiguous()
        code = _position(values, block)
        mass = _counts(code, onehot)
        size = mass.sum(2).gather(1, code) - 1.
        ids = code * c + target[None]
        own = mass.flatten(1).gather(1, ids) - 1.
        p = (own + PSEUDO * own_prior) / (size + PSEUDO)
        gains.append(torch.where(size > 0, (p / own_prior).log(), 0.).mean(1))
    return torch.cat(gains)


def _encode(code: Tensor, pairs: Tensor, n: int) -> Tensor:
    """Append collision-free two-axis addresses, including the missing sentinel."""
    if pairs.numel() == 0:
        return code
    a, b = pairs
    return torch.cat((code, code[a] * (n + 1) + code[b]), dim=0)


@dataclass
class KeyMemory:
    """Fixed-width table of exact group counts. Every count is from U only."""

    columns: Tensor
    values: Tensor
    pairs: Tensor
    keys: Tensor
    counts: Tensor
    prior: Tensor
    gain: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, axes: int = MAX_AXES) -> KeyMemory:
        """Select at most six columns using only leave-one-out gains on U."""
        if (x.ndim != 2 or len(x) < 2 or x.size(1) < 1 or y.shape != (len(x),)
                or classes < 2 or not 1 <= axes <= MAX_AXES or not torch.isfinite(x).all()):
            raise ValueError("Expected finite feature rows with one encoded class per row")
        hot = F.one_hot(y.long(), classes).float()
        gain = _screen(x, hot)
        width = min(axes, x.shape[1])
        columns = torch.argsort(gain, descending=True, stable=True)[:width]
        chosen = x.T.index_select(0, columns)
        values = torch.sort(chosen, 1).values.contiguous()
        pairs = list(combinations(range(width), 2))
        address = torch.tensor(pairs, dtype=torch.long, device=x.device).reshape(-1, 2).T.contiguous()
        code = _encode(_position(values, chosen), address, len(x))
        keys = torch.sort(code, 1).values.contiguous()
        rank = _position(keys, code)
        prior = (hot.sum(0) + 1.) / (len(x) + classes)
        return cls(columns, values, address, keys, _counts(rank, hot), prior, gain[columns])

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Log odds against the table prior. An unseen key contributes exactly zero."""
        if target.ndim != 2 or not len(target):
            raise ValueError("Expected a nonempty feature matrix")
        groups, n, c = self.counts.shape
        result = target.new_empty(len(target), c, groups, dtype=torch.float32)
        for rows, dest in zip(target.split(32768), result.split(32768)):
            values = rows.T.index_select(0, self.columns)
            code = _encode(_position(self.values, values), self.pairs, n)
            pos = _position(self.keys, code)
            hits = self.counts.gather(1, pos.clamp_max(n - 1)[..., None].expand(-1, -1, c))
            z = torch.log1p(hits / (PSEUDO * self.prior))
            centered = z - z.mean(2, keepdim=True)
            dest.copy_(torch.where((pos < n)[..., None], centered, 0.).permute(1, 2, 0))
        return result

    @property
    def width(self) -> int:
        """Return the number of addresses probed by each example."""
        return len(self.keys)

    def tensors(self) -> list[Tensor]:
        """Persistent dictionary tensors for memory accounting."""
        return [self.columns, self.values, self.pairs, self.keys, self.counts, self.prior, self.gain]


# ---- Same calibration mask for the old and enlarged evidence matrices
class _ExtraEvidence(Protocol):
    prior: Tensor

    @property
    def width(self) -> int: ...

    def read(self, target: Tensor) -> Tensor: ...


def _augment(basic: Tensor, extra: Tensor | None, width: int) -> Tensor:
    return basic if not width else torch.cat((basic, extra[:, :, :width]), dim=2)


@torch.no_grad()
def _messages(
    bank: FoldBank, memory: _ExtraEvidence, xq: Tensor, widths: dict[str, int],
) -> dict[str, RowMessage]:
    geo = bank.geometry
    labels, k = bank.y, len(bank.y)
    classes = len(memory.prior)
    if not widths or any(w < 0 or w > memory.width for w in widths.values()):
        raise ValueError("Invalid set of evidence widths")
    extra = memory.read(bank.x)
    count = torch.bincount(geo.calibration.y.long(), minlength=classes)
    rng = torch.Generator(device=labels.device).manual_seed(geo.seed + 143)
    order = torch.randperm(k, generator=rng, device=labels.device)
    first, second = order.tensor_split(2)
    scores = {tag: bank.x.new_empty(k + len(xq), classes, dtype=torch.float32) for tag in widths}
    for source, held in ((first, second), (second, first)):
        basic = bank.training(held)
        for tag, width in widths.items():
            terms = _augment(basic, extra, width)
            readout = FoldReadout.fit(terms[source], labels[source], count, k)
            scores[tag][held] = readout.apply(terms[held])
    basic = bank.training(order[:0])
    final = {
        tag: FoldReadout.fit(_augment(basic, extra, width), labels, count, k)
        for tag, width in widths.items()
    }
    q_terms = bank.predict(xq)
    more = memory.read(xq)
    for tag, width in widths.items():
        scores[tag][k:] = final[tag].apply(_augment(q_terms, more, width))
    return {tag: RowMessage(value, k, .5, fold_order=order) for tag, value in scores.items()}
