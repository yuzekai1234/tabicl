"""Learn shallow support addresses from predictive gains on disjoint row pairs.

Addresses are shared across rows of U, K, P and Q. At a given depth each
head chooses a single feature test, common to all prefixes of that head.
The score of a proposed test is the smoothed conditional log probability
of labels on a second subsample of U. The same U supplies the final
class-count tables. K, P and Q have no role in either operation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_calibration import _center


# ---- Bounded randomized search for a predictive next bit
def _predictive_gain(
    code: Tensor, labels: Tensor, prior: Tensor, leaves: int, strength: float = 8.,
) -> Tensor:
    """Predict labels of the second half from counts on the first half.

    The unsplit score is a constant over candidates. Inputs have shape
    (heads, candidates, sampled rows), with labels shared across heads.
    """
    classes = len(prior)
    left, right = code.chunk(2, dim=-1)
    fit, test = labels.chunk(2, dim=0)
    index = left * classes + fit
    counts = prior.new_zeros(*index.shape[:2], leaves * classes)
    counts.scatter_add_(-1, index, torch.ones_like(index, dtype=counts.dtype))
    counts = counts.view(*index.shape[:2], leaves, classes) + strength * prior
    hits = counts.flatten(2).gather(2, right * classes + test)
    total = counts.sum(-1).gather(2, right)
    return (hits / total).log().mean(-1)


def _choose(
    x: Tensor,
    y: Tensor,
    prior: Tensor,
    seed: int,
    heads: int,
    depth: int,
    candidates: int,
    sample: int,
    guided: bool,
) -> tuple[Tensor, Tensor]:
    """Select one predicate per depth and head, reusing earlier address bits."""
    gen = torch.Generator(device=x.device).manual_seed(seed + 13013)
    n, d = x.shape
    sample = min(sample, n)
    # Use the same proposal stream for supervised and unguided ablations.
    axes = torch.randint(d, (depth, heads, candidates), device=x.device, generator=gen)
    rows = torch.randint(n, axes.shape, device=x.device, generator=gen)
    bounds = x[rows, axes]
    old_cols, old_cuts = [], []
    for layer in range(depth):
        ix = torch.randperm(n, generator=gen, device=x.device)[:sample]
        columns, cuts = axes[layer], bounds[layer]
        selected = torch.zeros(heads, dtype=torch.long, device=x.device)
        if guided:
            z = x[ix].T.contiguous()
            code = y.new_zeros(heads, sample)
            for cols, values in zip(old_cols, old_cuts):
                code = 2 * code + (z[cols] <= values[:, None])
            bits = z[columns] <= cuts[..., None]
            score = _predictive_gain(2 * code[:, None] + bits, y[ix], prior, 2 << layer)
            selected = score.argmax(1)
        old_cols.append(columns.gather(1, selected[:, None]).flatten())
        old_cuts.append(cuts.gather(1, selected[:, None]).flatten())
    return torch.stack(old_cols), torch.stack(old_cuts)


def _address(x: Tensor, columns: Tensor, cuts: Tensor) -> Tensor:
    head_count = columns.size(1)
    code = columns.new_zeros(head_count, len(x))
    for cols, values in zip(columns, cuts):
        code.mul_(2).add_(x.T[cols] <= values[:, None])
    return code


# ---- Multi-resolution full-U class histograms
@dataclass
class BranchMemory:
    """An ensemble of symmetric binary trees used as multiscale lookup addresses."""

    columns: Tensor
    cuts: Tensor
    tables: list[Tensor]
    levels: tuple[int, ...]
    features: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        seed: int,
        heads: int = 24,
        levels: tuple[int, ...] = (4, 7, 10),
        candidates: int = 16,
        sample: int = 4096,
        guided: bool = True,
        shuffle: bool = False,
    ) -> BranchMemory:
        """Choose the address function on U and count every U row exactly once per head."""
        if (x.ndim != 2 or not x.size(1) or len(x) < 4 or y.shape != (len(x),) or not 2 <= classes <= 10
                or min(heads, candidates) < 1 or sample < 4 or not levels or min(levels) < 1
                or max(levels) > 15 or sorted(set(levels)) != list(levels)):
            raise ValueError("Invalid address search configuration")
        if heads * candidates * max(2**max(levels) * classes, min(sample, len(x))) > 1 << 25:
            raise ValueError("Candidate address tensors exceed the workspace budget")
        x, y = x.float(), y.long()
        prior = (torch.bincount(y, minlength=classes).float() + 1.) / (len(y) + classes)
        columns, cuts = _choose(x, y, prior, seed, heads, max(levels), candidates, sample, guided)
        if shuffle:
            # Preserve the learned address exactly. Only the votes are permuted.
            gen = torch.Generator(device=y.device).manual_seed(seed + 13033)
            y = y[torch.randperm(len(y), generator=gen, device=y.device)]
        count = x.new_zeros(heads, 2**max(levels) * classes)
        step = max(1, (1 << 22) // heads)
        for start in range(0, len(x), step):
            ix = slice(start, start + step)
            address = _address(x[ix], columns, cuts) * classes + y[ix]
            count.scatter_add_(1, address, torch.ones_like(address, dtype=torch.float32))
        tables = []
        for level in levels:
            tally = count.view(heads, 2**level, -1, classes).sum(2)
            tables.append(_center((tally + 8 * prior).log() - prior.log()))
        return cls(columns, cuts, tables, levels, x.size(1))

    @torch.no_grad()
    def retrieve(self, x: Tensor) -> Tensor:
        """Return the mean log class evidence under coarse through fine addresses."""
        if (x.ndim != 2 or not len(x) or x.size(1) != self.features
                or x.device != self.columns.device):
            raise ValueError("Expected feature rows matching the source")
        h, c = self.columns.size(1), self.tables[0].size(-1)
        step = max(1, (1 << 22) // (h * c))
        idx = torch.arange(h, device=x.device)[:, None]
        results = []
        for part in x.float().split(step):
            code = _address(part, self.columns, self.cuts)
            values = [t[idx, code >> (self.levels[-1] - b)].mean(0) for b, t in zip(self.levels, self.tables)]
            results.append(torch.stack(values, -1))
        return torch.cat(results)
