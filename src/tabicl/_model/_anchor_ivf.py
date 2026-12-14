"""Query a bounded number of inverted lists without creating extra ICL contexts.

An inverted list is a shallow address book, never a transformer input. The
same K supports are processed once, independent of the number of lists probed.
Every bank row belongs to exactly one list and padded entries get zero votes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ._anchor_calibration import _center
from ._metric import MetricMemory
from ._pages import _bisect


def _pack(choices: Tensor, groups: int, tile: int) -> tuple[Tensor, Tensor, Tensor]:
    """Pack selected query/list pairs for batched matrix multiplication.

    Give each group an extra tile-1 addresses before taking the integer
    quotient, so adjacent groups never share a tile. Avoid a device sync
    for reading per-list query counts. Every original pair is restored once.
    """
    paths = choices.size(1)
    owner, order = choices.flatten().sort()
    position = torch.arange(len(owner), device=owner.device) + owner * (tile - 1)
    blocks = math.ceil((len(owner) + (groups - 1) * (tile - 1)) / tile)
    lists = owner.new_zeros(blocks).scatter_(0, position // tile, owner)
    query = order.new_zeros(blocks * tile).scatter_(0, position, order // paths)
    original = torch.empty_like(position).scatter_(0, order, position)
    return lists, query.view(blocks, tile), original


@dataclass
class InvertedBank:
    """Support-trained approximate neighbor retrieval with exact within-list scoring."""

    centers: Tensor
    norm: Tensor
    ids: Tensor
    keys: Tensor
    bias: Tensor
    mean: Tensor
    scale: Tensor
    size: int

    @classmethod
    @torch.no_grad()
    def build(cls, memory: MetricMemory, seed: int, width: int = 128) -> InvertedBank:
        """Balance list sizes using bisection in the learned diagonal metric."""
        n, device = len(memory.bank), memory.bank.device
        if width < 1 or not n:
            raise ValueError("Expected a positive list width and a nonempty support bank")
        depth = min(10, max(0, int(math.log2(max(1, n // width)))))
        groups = 2 ** depth
        order = _bisect(memory.bank * memory.precision.sqrt(), depth, seed)
        cuts = torch.arange(groups + 1, device=device) * n // groups
        pos = cuts[:-1, None] + torch.arange(math.ceil(n / groups), device=device)
        valid = pos < cuts[1:, None]
        ids = order[pos.clamp_max(n - 1)]
        x = memory.bank[ids]
        center = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        weights = center * memory.precision
        norm = -(weights * center).sum(-1)
        keys = x * memory.precision
        bias = -(keys * x).sum(-1)
        bias.masked_fill_(~valid, -torch.inf)
        return cls(weights, norm, ids, keys, bias, memory.mean, memory.scale, n)

    def _lookup(self, z: Tensor, paths: int, k: int, tile: int) -> Tensor:
        groups, width, d = self.keys.shape
        proximity = torch.addmm(self.norm, z, self.centers.T, alpha=2)
        chosen = proximity.topk(paths, dim=1).indices
        lists, rows, restore = _pack(chosen, groups, tile)
        scores = torch.baddbmm(
            self.bias[lists, None, :], z[rows].view(-1, tile, d), self.keys[lists].transpose(1, 2), alpha=2,
        )
        ranked = scores.view(-1, width)[restore].view(len(z), -1).topk(k, dim=1).indices
        group = chosen.gather(1, ranked // width)
        return self.ids[group, ranked % width]

    @torch.no_grad()
    def search(self, x: Tensor, k: int = 64, probes: int = 6, tile: int = 32) -> Tensor:
        """Return up to k unique row IDs. No queries affect any support list."""
        if (x.ndim != 2 or x.size(1) != self.keys.size(-1) or min(k, probes, tile, len(x)) < 1
                or x.device != self.keys.device):
            raise ValueError("Incompatible query or search parameters")
        k = min(self.size, k)
        groups, width, d = self.keys.shape
        paths = min(groups, max(probes, math.ceil(k / (self.size // groups))))
        # Bound both batched GEMM inputs and the output score tile. For
        # large widths use fewer query rows but keep all requested paths.
        limit = max(1, (1 << 24) // (paths * width * max(1, math.ceil(d / tile))))
        result = []
        with torch.autocast(x.device.type, enabled=False):
            for part in x.split(limit):
                z = ((part.float() - self.mean) / self.scale).clamp(-6, 6)
                result.append(self._lookup(z, paths, k, tile))
        return torch.cat(result)


def neighbor_groups(ids: Tensor, labels: Tensor, classes: int) -> Tensor:
    """Read smoothed labels from the disjoint U bank at four neighborhood scales."""
    if ids.ndim != 2 or not ids.size(1) or classes < 2:
        raise ValueError("Expected ranked neighbor IDs and at least two classes")
    counts = torch.zeros(len(ids), classes, device=ids.device)
    values = []
    last = 0
    for size in (1, 4, 16, 64):
        y = labels[ids[:, last:size]].long()
        counts.scatter_add_(1, y, torch.ones_like(y, dtype=counts.dtype))
        values.append(_center((counts + 1 / classes).log()))
        last = size
    return torch.stack(values, -1)
