"""Fit joint log-odds for recurring categorical conjunctions in omitted rows.

Use via study_selective_polynomial.py. Select a bounded, prefix-closed
set of indicators without reading the labels. Instead of summing marginal
rule contrasts, jointly deconfound the indicators with a ridge multinomial
readout. Calibrate the snapshots on the disjoint real supports. This is a
task-local shallow fit and all its matrix products count toward the bill.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

import _selective_orbits as symbols


# ---- Support-only feature screening and expansion
SAMPLE = 65536
ATOMS = 224
LIMITS = (2048, 3072, 2048)
STEPS = (12, 36, 84)
CHUNK = 4096
FLOOR = 12


def _alphabet(x: Tensor) -> tuple[Tensor, Tensor]:
    """One shared modal reference per equal-cardinality group, estimated on U."""
    columns, levels, frequencies = [], [], []
    for size, cols, values in symbols._groups(x):
        if size > 16:
            continue
        # Use order statistics to avoid allocating one-hot features over
        # all candidate rows and all common alphabets simultaneously.
        raw = x.T.index_select(0, cols).contiguous().sort(1).values
        count = torch.searchsorted(raw, values, right=True) - torch.searchsorted(raw, values)
        reference = count.sum(0).argmax()
        keep = (count >= FLOOR) & (torch.arange(size, device=x.device) != reference)
        columns.append(cols[:, None].expand_as(keep)[keep])
        levels.append(values[keep])
        frequencies.append(count[keep])
    if not columns:
        return torch.empty(0, device=x.device, dtype=torch.long), x.new_empty(0)
    col, val, freq = map(torch.cat, (columns, levels, frequencies))
    if len(col) > ATOMS:
        order = freq.argsort(descending=True, stable=True)[:ATOMS].sort().values
        col, val = col[order], val[order]
    return col, val


def _active(x: Tensor, cols: Tensor, levels: Tensor) -> Tensor:
    return x.index_select(1, cols).eq(levels[None])


def _hits(z: Tensor, terms: Tensor) -> Tensor:
    out = z.index_select(1, terms[:, 0])
    for i in range(1, terms.size(1)):
        out.logical_and_(z.index_select(1, terms[:, i]))
    return out


def _extend(
    z: Tensor, columns: Tensor, parent: Tensor, max_terms: int,
) -> Tensor:
    """Frequent product search with no label or query features in the objective."""
    # Entries of the product are exact counts below the float32 integer limit.
    mass = _hits(z, parent).float().T @ z.float()
    same_field = (columns[parent][:, :, None] == columns[None, None, :]).any(1)
    repeated = torch.arange(len(columns), device=z.device)[None] <= parent[:, -1:]
    mass.masked_fill_(same_field | repeated, 0.)
    # No order effects from topk ties inside this finite screening set.
    index = mass.flatten().argsort(descending=True, stable=True)[:max_terms]
    index = index[mass.flatten()[index] >= FLOOR]
    return torch.cat((parent[index // len(columns)], (index % len(columns))[:, None]), 1)


# ---- Joint fit, with iterative products in the observed feature space
def _fit(z: Tensor, y: Tensor, c: int, penalty: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return three centered regularized logits without a square example kernel."""
    if z.ndim != 2 or not z.size(1) or y.shape != (len(z),) or c < 2 or penalty <= 0:
        raise ValueError("Expected observed indicators, labels and positive regularization")
    n, d = z.shape
    design = z.float()
    mean = design.mean(0)
    scale = (4. * penalty + n * mean * (1. - mean)).rsqrt()
    design.sub_(mean).mul_(scale)
    hot = F.one_hot(y.long(), c).float()
    prior = (hot.sum(0) + 1.).log()
    # Diagonal scaling in design coordinates leaves the penalty in original
    # units. Fit the intercept separately, using normalized constants.
    ridge = scale[:, None].square() * penalty
    # Power iteration on the centered design. The softmax Jacobian is
    # bounded by 1/2. This is a conservative step estimate, not a bound
    # certified by eigendecomposition. Use a fixed iteration budget.
    v = torch.arange(1, d + 1, dtype=torch.float32, device=z.device).cos()[:, None]
    for _ in range(10):
        v = design.T @ (design @ v)
        norm = v.square().sum().sqrt().clamp_min(1.)
        v = v / norm
    step = (.65 * norm + .25).reciprocal()
    w = p = hot.new_zeros(d, c)
    a = b = prior
    weights, offsets = [], []
    for t in range(1, STEPS[-1] + 1):
        error = (design @ p + b).softmax(1) - hot
        new = p - step * (design.T @ error + ridge * p)
        shift = b - error.mean(0)
        inertia = (t - 1.) / (t + 2.)
        p = new + inertia * (new - w)
        b = shift + inertia * (shift - a)
        w, a = new, shift
        if t in STEPS:
            weights.append(w * scale[:, None])
            offsets.append(a)
    return mean, torch.cat(weights, 1), torch.cat(offsets)


@dataclass
class Interaction:
    """A vocabulary and one fitted coefficient for every retained product and class."""

    columns: Tensor
    levels: Tensor
    terms: tuple[Tensor, ...]
    mean: Tensor
    weight: Tensor
    offset: Tensor
    classes: int
    rows: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, depth: int,
        *, shuffle: bool = False, fraction: int = 1, penalty: float = 3.,
    ) -> Interaction:
        """Fit on U only, optionally permuting U labels or retaining a nested fraction."""
        if (x.ndim != 2 or not len(x) or y.shape != (len(x),) or classes < 2 or not 1 <= depth <= 4
                or fraction not in (1, 2, 4, 8) or penalty <= 0):
            raise ValueError("Incompatible interaction study")
        g = torch.Generator(device=x.device).manual_seed(seed + 17893)
        subset = torch.randperm(len(x), device=x.device, generator=g)[:min(SAMPLE, (len(x) + fraction - 1) // fraction)]
        x, y = x[subset], y[subset]
        if shuffle:
            y = y[torch.randperm(len(x), device=x.device, generator=g)]
        cols, levels = _alphabet(x)
        if not len(cols):
            return cls(cols, levels, (), levels, x.new_empty(0, 0), levels, classes, len(x))
        z = _active(x, cols, levels)
        terms = [torch.arange(len(cols), device=x.device)[:, None]]
        for bound in LIMITS[:depth - 1]:
            block = _extend(z, cols, terms[-1], bound)
            if not len(block):
                break
            terms.append(block)
        observed = torch.cat([_hits(z, t) for t in terms], 1)
        mean, weight, offset = _fit(observed, y, classes, penalty)
        if not torch.isfinite(weight).all() or not torch.isfinite(offset).all():
            raise ValueError("Unstable fitted interaction")
        return cls(cols, levels, tuple(terms), mean, weight, offset, classes, len(x))

    @torch.no_grad()
    def read(self, x: Tensor) -> Tensor:
        """Evaluate on independent rows. Return no terms for an empty dictionary."""
        if not self.terms or not len(x):
            return x.new_empty(len(x), self.classes, len(STEPS) if self.terms else 0)
        out = []
        for group in x.split(CHUNK):
            z = _active(group, self.columns, self.levels)
            observed = torch.cat([_hits(z, t) for t in self.terms], 1)
            value = (observed.float() - self.mean) @ self.weight + self.offset
            value = value.view(len(group), len(STEPS), self.classes).transpose(1, 2)
            out.append(value - value.mean(1, keepdim=True))
        return torch.cat(out)

    def tensors(self) -> list[Tensor]:
        """Return all fitted statistics and addresses."""
        return [self.columns, self.levels, *self.terms, self.mean, self.weight, self.offset]
