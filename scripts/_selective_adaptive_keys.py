"""Choose scarce exact lookup slots by predictive gain over simpler cells.

Use via study_selective_adaptive_keys.py. Estimation and key selection see
U only. All methods expose at most 21 channels, regardless of table width.
The score is a leave-one-out heuristic on U, not a test-time risk estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_key_memory import _counts, _position, _screen


# ---- One sentinel column contributes only zeros. Unseen feature values have digit n.
WIDTH = 10
SLOTS = 21
MASS = (1., 4., 16., 64.)
KINDS = ("sharp", "cross", "third")


def _address(raw: Tensor, layout: Tensor, n: int) -> Tensor:
    if (raw.ndim != 2 or layout.ndim != 2 or layout.size(1) != 3
            or n < 2 or (n + 1) ** 3 > 2**63):
        raise ValueError("Invalid or overflowing mixed-radix address")
    z = F.pad(raw, (0, 0, 0, 1))
    a, b, c = layout.T
    return (z[a] * (n + 1) + z[b]) * (n + 1) + z[c]


def _layouts(width: int, kind: str, device: torch.device) -> tuple[Tensor, Tensor]:
    if not 1 <= width <= WIDTH or kind not in KINDS:
        raise ValueError("Unexpected exact-cell budget")
    terms = [(i,) for i in range(width)]
    terms.extend(combinations(range(width), 2))
    if kind == "third":
        terms.extend(combinations(range(min(width, 6)), 3))
    parent = {row: i for i, row in enumerate(terms)}
    digits, prev = [], []
    for row in terms:
        digits.append([*row, *([width] * (3 - len(row)))])
        indexes = [parent[s] for s in combinations(row, len(row) - 1)] if len(row) > 1 else []
        prev.append([*indexes, *([len(terms)] * (3 - len(indexes)))])
    return torch.tensor(digits, device=device), torch.tensor(prev, device=device)


def _likelihood(address: Tensor, hot: Tensor) -> tuple[Tensor, Tensor]:
    """Fit smoothing by leave-one-out log probability with a leave-one-out prior."""
    n, classes = hot.shape
    if len(address.shape) != 2 or address.size(1) != n or n < 2:
        raise ValueError("Mismatched U keys")
    sorted_keys = address.sort(1).values.contiguous()
    locations = _position(sorted_keys, address)
    hist = _counts(locations, hot)
    size = hist.sum(2).gather(1, locations) - 1.
    ids = locations * classes + hot.argmax(1)[None]
    own = hist.flatten(1).gather(1, ids) - 1.
    base = ((hot.sum(0) - hot + 1.) * hot).sum(1) / (n - 1 + classes)
    scores = []
    for alpha in MASS:
        prob = (own + alpha * base) / (size + alpha)
        scores.append(torch.where(size > 0, (prob / base).log(), 0.).mean(1))
    gain, best = torch.stack(scores).max(0)
    return gain, hot.new_tensor(MASS)[best]


@dataclass
class AdaptiveKeys:
    """A dictionary of fixed-width supervised addresses chosen on unselected rows."""

    columns: Tensor
    values: Tensor
    layout: Tensor
    keys: Tensor
    counts: Tensor
    prior: Tensor
    strength: Tensor
    gain: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, kind: str = "third") -> AdaptiveKeys:
        """Choose six marginal and at most fifteen incremental interaction features."""
        if (x.ndim != 2 or len(x) < 2 or y.shape != (len(x),) or x.size(1) < 1 or classes < 2
                or kind not in KINDS or not torch.isfinite(x).all()):
            raise ValueError("Invalid omitted partition")
        n, d = x.shape
        hot = F.one_hot(y.long(), classes).float()
        size = min(6 if kind == "sharp" else WIDTH, d)
        columns = _screen(x, hot).argsort(descending=True, stable=True)[:size]
        group = x.T.index_select(0, columns)
        values = group.sort(1).values.contiguous()
        code = _position(values, group)
        layout, parent = _layouts(size, kind, x.device)
        chunk = max(1, 6_000_000 // (n * classes))
        gains, scales = [], []
        for rows in layout.split(chunk):
            gain, strength = _likelihood(_address(code, rows, n), hot)
            gains.append(gain)
            scales.append(strength)
        quality = torch.cat(gains)
        marginal = min(6, size)
        keep = torch.arange(marginal, device=x.device)
        incremental = quality - F.pad(quality, (0, 1))[parent].max(1).values
        if kind == "sharp":
            # Identical address set and order as the fixed-pseudocount A261 control.
            keep = torch.arange(len(layout), device=x.device)
        else:
            chosen = incremental[size:].argsort(descending=True, stable=True)[:SLOTS - marginal]
            keep = torch.cat((keep, size + chosen))
        layout = layout[keep]
        addr = _address(code, layout, n)
        keys = addr.sort(1).values.contiguous()
        counts = _counts(_position(keys, addr), hot)
        prior = (hot.sum(0) + 1.) / (n + classes)
        return cls(columns, values, layout, keys, counts, prior, torch.cat(scales)[keep], incremental[keep])

    @property
    def width(self) -> int:
        """Number of retained class contrasts per target row."""
        return len(self.keys)

    @torch.no_grad()
    def read(self, x: Tensor) -> Tensor:
        """Return centered log-ratios to the U prior, zero for unobserved keys."""
        if x.ndim != 2 or not len(x):
            raise ValueError("Empty or malformed target")
        width, n, c = self.counts.shape
        out = self.prior.new_empty(len(x), c, width)
        for rows, dest in zip(x.split(32768), out.split(32768)):
            raw = _position(self.values, rows.T.index_select(0, self.columns))
            ids = _position(self.keys, _address(raw, self.layout, n))
            hist = self.counts.gather(1, ids.clamp_max(n - 1)[..., None].expand(-1, -1, c))
            z = torch.log1p(hist / (self.strength[:, None, None] * self.prior))
            z -= z.mean(2, keepdim=True)
            dest.copy_(torch.where((ids < n)[..., None], z, 0.).permute(1, 2, 0))
        return out

    def tensors(self) -> list[Tensor]:
        """Retained storage, excluding temporary U search scores."""
        return list(vars(self).values())
