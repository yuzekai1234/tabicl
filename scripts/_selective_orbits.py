"""Histogram addresses for columns with a shared empirical alphabet size.

Use with measure_selective_augmented.py. A column's rank alphabet is
estimated from the training features. Repeated ranks across several columns
are potential relations, not evidence that the columns have shared units.
Each address gets a separate contrast in the cross-fitted calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F


# ---- Bounded support-defined vocabulary and exchangeable groups
MAX_VALUES = 32
MAX_GROUPS = 3
MAX_COLUMNS = 128
SAMPLE = 4096


def _groups(x: Tensor) -> Iterator[tuple[int, Tensor, Tensor]]:
    if x.ndim != 2 or not len(x) or not x.size(1):
        raise ValueError("Specify a nonempty support table")
    # A prefix can rule out a wide alphabet but cannot establish its width.
    probe = x[:SAMPLE].T.contiguous().sort().values
    small = (probe[:, 1:] != probe[:, :-1]).sum(1) < MAX_VALUES
    columns = small.nonzero().flatten()
    if len(columns) < 3:
        return
    values = x.T.index_select(0, columns).contiguous().sort().values
    start = torch.ones_like(values, dtype=torch.bool)
    start[:, 1:] = values[:, 1:] != values[:, :-1]
    counts = start.sum(1)
    pools = [(m, (counts == m).nonzero().flatten()) for m in sorted(set(counts.tolist())) if 2 <= m <= MAX_VALUES]
    pools = [(m, ids[:MAX_COLUMNS]) for m, ids in pools if len(ids) >= 3]
    for size, ids in sorted(pools, key=lambda p: (-len(p[1]), p[0]))[:MAX_GROUPS]:
        vocab = values[ids][start[ids]].view(len(ids), size)
        yield size, columns[ids], vocab.contiguous()


@dataclass
class Alphabet:
    """One set of equal-width ranked vocabularies and an optional rank relabeling."""

    columns: Tensor
    values: Tensor
    codes: Tensor
    radix: Tensor

    @classmethod
    def fit(cls, cols: Tensor, values: Tensor, seed: int, scramble: bool) -> Alphabet:
        """Store a map from each feature to a shared index or to a matched null."""
        n, m = values.shape
        if n < 3 or m < 2 or cols.shape != (n,) or n > MAX_COLUMNS or m > MAX_VALUES:
            raise ValueError("Unsupported alphabet group")
        code = torch.arange(m, device=cols.device).expand(n, -1).contiguous()
        if scramble:
            rng = torch.Generator(device=cols.device).manual_seed(seed + 728 + m)
            code = torch.rand((n, m), generator=rng, device=cols.device).argsort(1)
        # Use a bounded prefix of the descending counts if the radix would overflow.
        digits = min(n, m, 61 // n.bit_length())
        radix = cols.new_tensor([(n + 1) ** i for i in range(digits)])
        return cls(cols, values, code, radix)

    def address(self, target: Tensor) -> Tensor:
        """Read a partition of the row, its diversity, and the extent of occupied ranks."""
        m = self.values.size(1)
        z = target.T.index_select(0, self.columns).contiguous()
        pos = torch.searchsorted(self.values, z).clamp_max(m - 1)
        valid = self.values.gather(1, pos) == z
        code = self.codes.gather(1, pos)
        hist = code.new_zeros(len(target), m)
        hist.scatter_add_(1, code.T, valid.T.long())
        counts = hist.sort(1, descending=True).values[:, :len(self.radix)]
        profile = (counts * self.radix).sum(1)
        diverse = hist.gt(0).sum(1)
        extent = code.masked_fill(~valid, -1).amax(0) - code.masked_fill(~valid, m).amin(0)
        names = torch.stack((profile, diverse, (m + 1) * diverse + extent))
        # A previously unknown value is never converted into an existing key.
        return names.masked_fill(~valid.all(0)[None], -1)

    def tensors(self) -> list[Tensor]:
        return [self.columns, self.values, self.codes, self.radix]


def _keys(groups: list[Alphabet], target: Tensor) -> Tensor:
    if not groups:
        return torch.empty((0, len(target)), device=target.device, dtype=torch.long)
    return torch.cat([a.address(target) for a in groups], dim=0)


# ---- One label count dictionary per address. K votes can be hidden together.
@dataclass
class OrbitMemory:
    """Full or active-only histogram with exact held-out subtraction.

    The training table is ordered U then K. Only K votes are removed by a
    holdout. Each supervised K row also removes itself from its own inputs.
    """

    groups: list[Alphabet]
    bank: Tensor
    mass: Tensor
    active: Tensor
    votes: Tensor
    prior: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        k: int,
        seed: int,
        *,
        scramble: bool = False,
        active_only: bool = False,
    ) -> OrbitMemory:
        """Fit all dictionaries using the training split and no query rows."""
        if y.shape != (len(x),) or not 2 <= k < len(x) or classes < 2:
            raise ValueError("Need U first, K last and at least two classes")
        groups = [Alphabet.fit(ids, vocab, seed, scramble) for _, ids, vocab in _groups(x)]
        all_keys = torch.cat([_keys(groups, part) for part in x.split(32768)], 1)
        fixed = all_keys[:, -k:].contiguous() if active_only else all_keys
        bank = fixed.sort(1).values
        hot = F.one_hot(y.long(), classes).float()
        prior = (hot[:-k].sum(0) + 1.) / (len(y) - k + classes)
        terms = hot[-bank.size(1):]
        cells = torch.searchsorted(bank, fixed) if groups else fixed
        mass = hot.new_zeros(*bank.shape, classes)
        mass.scatter_add_(1, cells[..., None].expand(-1, -1, classes), terms[None].expand(len(groups) * 3, -1, -1))
        return cls(groups, bank, mass, cells[:, -k:].contiguous(), hot[-k:].clone(), prior)

    @property
    def width(self) -> int:
        """Channel count after grouping."""
        return len(self.bank)

    def _features(self, votes: Tensor) -> Tensor:
        weight = torch.log1p(votes / (4. * self.prior))
        return (weight - weight.mean(2, keepdim=True)).permute(1, 2, 0)

    @torch.no_grad()
    def training(self, held: Tensor) -> Tensor:
        """Exclude every held-out label and any visible row's own label."""
        if not self.groups:
            return self.prior.new_empty(len(self.votes), len(self.prior), 0)
        votes = self.votes.clone()
        counts = self.mass
        if len(held):
            counts = counts.clone()
            cell = self.active[:, held, None].expand(-1, -1, len(self.prior))
            counts.scatter_add_(1, cell, -votes[held][None].expand(self.width, -1, -1))
            votes[held] = 0
        ids = self.active[..., None].expand(-1, -1, len(self.prior))
        return self._features(counts.gather(1, ids) - votes[None])

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Return independent class contrasts for a new batch."""
        if not self.groups:
            return self.prior.new_empty(len(target), len(self.prior), 0)
        keys = _keys(self.groups, target)
        pos = torch.searchsorted(self.bank, keys).clamp_max(self.bank.size(1) - 1)
        observed = self.bank.gather(1, pos) == keys
        cells = self.mass.gather(1, pos[..., None].expand(-1, -1, len(self.prior)))
        return self._features(cells.masked_fill(~observed[..., None], 0.))

    def tensors(self) -> list[Tensor]:
        """Return fitted storage including the masks needed during calibration."""
        return [self.bank, self.mass, self.active, self.votes, self.prior] + [
            t for group in self.groups for t in group.tensors()
        ]
