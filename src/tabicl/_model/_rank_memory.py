"""Use support labels to guide retrieval in the original feature memory.

Hold out a small random sample of support rows. A column is useful if searching
its one-dimensional ordering predicts these held-out labels better than a
constant class prior. This permits nonmonotone signal and exact ties. The final
index uses every support row, including those used for the internal diagnostic.
No query is used to choose the metric. There is no pretrained metric network.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._evidence import VoteIndex, Votes, _normalized


# ---- Ordered neighborhoods
def _bounds(ordered: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
    values = x.T.contiguous()
    return torch.searchsorted(ordered, values), torch.searchsorted(ordered, values, right=True)


def _rank(ordered: Tensor, x: Tensor) -> Tensor:
    """Map independent rows to midranks of the support empirical CDF."""
    left, right = _bounds(ordered, x)
    return ((left + right).T.float() / ordered.size(1) - 1) * math.sqrt(3)


def _local_counts(
    ordered: Tensor,
    prefix: Tensor,
    left: Tensor,
    right: Tensor,
    width: int,
) -> tuple[Tensor, Tensor]:
    """Read a rank window, keeping the whole query tie and both boundary ties."""
    n = ordered.size(1)
    width = min(n, width)
    lo = ((left + right - width) // 2).clamp(0, n - width)
    hi = lo + width
    # A large exact match can occupy more than the nominal window.
    lo = lo.minimum(left)
    hi = hi.maximum(right)
    lo = torch.searchsorted(ordered, ordered.gather(1, lo))
    hi = torch.searchsorted(ordered, ordered.gather(1, hi - 1), right=True)
    axis = torch.arange(len(ordered), device=ordered.device)[:, None]
    return prefix[axis, hi] - prefix[axis, lo], hi - lo


def _probe_skill(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    widths: tuple[int, ...] = (8, 64, 512),
) -> Tensor:
    """Estimate per-column held-out log-score gain with a one-standard-error penalty."""
    n, d = x.shape
    size = min(2048, n // 4)
    if size < 32:
        return x.new_zeros(d, dtype=torch.float32)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=x.device)
    hold, train = perm[:size], perm[size:]
    labels = y[train].long()
    prior = (torch.bincount(labels, minlength=classes).float() + 1) / (len(labels) + classes)
    target = y[hold].long()
    baseline = prior[target]
    skills = []
    # Cap temporary class prefixes. Only one scalar per column survives.
    group = max(1, min(d, (1 << 23) // (classes * n)))
    for part in x.split(group, dim=1):
        ordered, order = part[train].T.contiguous().sort()
        left, right = _bounds(ordered, part[hold])
        prefix = F.one_hot(labels[order], classes).cumsum(1, dtype=torch.float32)
        prefix = F.pad(prefix, (0, 0, 1, 0))
        gains = []
        for width in widths:
            counts, total = _local_counts(ordered, prefix, left, right, width)
            correct = counts.gather(2, target[None, :, None].expand(part.size(1), -1, 1)).squeeze(2)
            prediction = (correct + 3 * baseline) / (total + 3)
            delta = prediction.log() - baseline.log()
            sigma, mean = torch.std_mean(delta, dim=1, correction=0)
            gains.append(mean - sigma / math.sqrt(size))
        skills.append(torch.stack(gains).amax(0).clamp_min(0))
    return torch.cat(skills)


# ---- Full-memory retrieval
@dataclass
class RankMemory:
    """A sorted feature bank and one weighted angular key per support row.

    'rank' is the equal-weight control. 'guided' uses support-only label skill
    to scale the midranks. 'guided_raw' applies those weights to standardized
    raw features. All three variants use the same label readout as VoteIndex.
    """

    bank: VoteIndex
    ordered: Tensor | None
    skill: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, seed: int, mode: str) -> RankMemory:
        """Build the complete index once, independently of the production queries."""
        if (x.ndim != 2 or not len(x) or not x.size(1) or y.shape != (len(x),)
                or mode not in ("rank", "guided", "guided_raw")):
            raise ValueError("Expected aligned support rows and a valid metric")
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            skill = x.new_zeros(x.size(1)) if mode == "rank" else _probe_skill(x, y, classes, seed)
            strength = skill.sqrt()
            strength = (strength + 1e-5) / (strength.mean() + 1e-5)
            # Keep a floor on every feature for interactions with weak marginals.
            weight = (0.25 + 0.75 * strength).sqrt()
            if mode == "guided_raw":
                ordered = None
                scale, mean = torch.std_mean(x, dim=0, correction=0)
                scale = scale.clamp_min(1e-5) / weight
                z = x
            else:
                ordered = x.T.contiguous().sort().values
                scale = weight.reciprocal()
                mean = torch.zeros_like(scale)
                z = _rank(ordered, x)
            keys = _normalized(z, scale, mean).T
            return cls(VoteIndex(keys, y.long(), scale, mean, classes), ordered, skill)

    def lookup(self, x: Tensor) -> Votes:
        """Retrieve multiscale evidence with query-independent calibration."""
        features = _rank(self.ordered, x.float()) if self.ordered is not None else x
        return self.bank.lookup(features)
