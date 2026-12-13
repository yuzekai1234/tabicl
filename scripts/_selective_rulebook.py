"""Discover short categorical conjunctions on the omitted support only.

Use via measure_selective_rules.py. Expand equal-rank pairs by one literal
at a time, with distinct fields, bounded alphabet and beam. Search scores
are evaluated on U only. Recount the chosen rules on all U. No query or
active label is used to propose, screen, or count a rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

import _selective_orbits as orbits


# ---- All budgets are independent of K
MAX_LITERALS = 160
MAX_FIELDS = 52
PILOT = 16384
BEAM = 3072
RETAIN = 256
DEPTH = (3, 4, 5)
BATCH = 16384


def _literals(x: Tensor, ids: Tensor, values: Tensor) -> Tensor:
    """Exact match. Unknown categories satisfy no literal for that field."""
    return x.index_select(1, ids).unsqueeze(-1).eq(values).flatten(1)


def _match(z: Tensor, pattern: Tensor) -> Tensor:
    """Evaluate a bounded list of literal conjunctions in parallel."""
    match = z.index_select(1, pattern[:, 0])
    for j in range(1, pattern.size(1)):
        match.logical_and_(z.index_select(1, pattern[:, j]))
    return match


def _seed_pairs(n: int, m: int, device: torch.device) -> Tensor:
    pair = torch.triu_indices(n, n, 1, device=device).T
    return (m * pair[:, None] + torch.arange(m, device=device)[None, :, None]).reshape(-1, 2)


def _retain(choices: Tensor, score: Tensor, size: int) -> Tensor:
    """Canonicalize by literal order and retain the highest score over all parents."""
    power = choices.new_tensor([MAX_LITERALS ** i for i in range(choices.size(1))])
    keys = (choices.sort(dim=1).values * power).sum(1)
    distinct, groups = keys.unique(sorted=True, return_inverse=True)
    maximum = score.new_full((len(distinct),), -torch.inf)
    maximum.scatter_reduce_(0, groups, score.float(), reduce="amax")
    select = maximum.argsort(descending=True, stable=True)[:size]
    valid = torch.isfinite(maximum[select])
    return distinct[select[valid], None].div(power, rounding_mode="floor") % MAX_LITERALS


def _step(z: Tensor, hot: Tensor, prior: Tensor, m: int, beam: Tensor) -> Tensor:
    """Find extensions with high marginal or high conditional class contrast."""
    # Integer counts up to PILOT are exactly representable in float32.
    mask = _match(z, beam).float()
    a = z.float()
    total = mask.T @ a
    anchor = mask.T @ hot
    parent = (anchor + 8. * prior) / (anchor.sum(1, keepdim=True) + 8.)
    global_score = torch.zeros_like(total)
    gain = torch.zeros_like(total)
    for j in range(hot.size(1)):
        count = mask.T @ (a * hot[:, j, None])
        freq = (count + 8. * prior[j]) / (total + 8.)
        global_score += (freq - prior[j]).square() / (prior[j] + .02)
        gain += (freq - parent[:, j, None]).square() / (parent[:, j, None] + .02)
    code = torch.arange(z.size(1), device=z.device)
    cols = (beam // m)[:, :, None]
    valid = (total >= 8.) & ((code // m) != cols).all(1)
    homogeneous = ((beam[:, :1] % m) == (code % m)) & ((beam % m) == (beam[:, :1] % m)).all(1, keepdim=True)
    score = (gain + .2 * global_score) * total.sqrt()
    score.masked_fill_(~valid, -torch.inf)
    # Nominate one same-rank conjunction per parent in addition to two free extensions.
    top = score.topk(2, 1)
    same = score.masked_fill(~homogeneous, -torch.inf).max(1, keepdim=True)
    ids = torch.cat((top.indices, same.indices), 1)
    rating = torch.cat((top.values, same.values), 1).flatten()
    proposed = torch.cat((beam[:, None].expand(-1, ids.size(1), -1), ids[..., None]), dim=2)
    return _retain(proposed.flatten(0, 1), rating, BEAM)


def _count(x: Tensor, hot: Tensor, cols: Tensor, values: Tensor, patterns: Tensor) -> Tensor:
    counts = hot.new_zeros(len(patterns), hot.size(1))
    for chunk, target in zip(x.split(BATCH), hot.split(BATCH)):
        z = _literals(chunk, cols, values)
        counts.add_(_match(z, patterns).float().T @ target)
    return counts


@dataclass
class RuleBook:
    """Address support examples by the training-only relationships they satisfy."""

    columns: Tensor
    values: Tensor
    patterns: list[Tensor]
    contrasts: list[Tensor]
    prior: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, seed: int, *, shuffle: bool = False) -> RuleBook:
        """Learn generic tests on one broad low-cardinality alphabet of U."""
        if y.shape != (len(x),) or len(y) < 2 or classes < 2:
            raise ValueError("Expected a labeled support sample")
        rng = torch.Generator(device=x.device).manual_seed(seed + 30175)
        ids = torch.randperm(len(y), generator=rng, device=x.device)[:PILOT]
        if shuffle:
            y = y[torch.randperm(len(y), generator=rng, device=y.device)]
        hot = F.one_hot(y.long(), classes).float()
        prior = (hot.sum(0) + 1.) / (len(hot) + classes)
        pool = next(orbits._groups(x), None)
        if pool is None:
            return cls(ids[:0].clone(), x.new_empty(0, 0), [], [], prior)
        m, cols, values = pool
        n = min(len(cols), MAX_FIELDS, MAX_LITERALS // m)
        cols, values = cols[:n].clone(), values[:n].clone()
        beam = _seed_pairs(n, m, x.device)
        z = _literals(x[ids], cols, values)
        sample = hot[ids]
        patterns, contrasts = [], []
        for depth in DEPTH:
            if depth > n or not len(beam):
                break
            beam = _step(z, sample, prior, m, beam)
            if not len(beam):
                break
            saved = beam[:RETAIN].clone()
            count = _count(x, hot, cols, values, saved)
            prob = (count + 8. * prior) / (count.sum(1, keepdim=True) + 8.)
            lift = (prob / prior).log()
            patterns.append(saved)
            contrasts.append(lift - lift.mean(1, keepdim=True))
        return cls(cols, values, patterns, contrasts, prior)

    @property
    def width(self) -> int:
        """Number of additional channels, possibly zero."""
        return 3 * len(self.patterns)

    def tensors(self) -> list[Tensor]:
        """Return all persistent storage for model accounting."""
        return [self.columns, self.values, self.prior, *self.patterns, *self.contrasts]

    def _read(self, x: Tensor) -> Tensor:
        z = _literals(x, self.columns, self.values)
        channels = []
        for terms, contrast in zip(self.patterns, self.contrasts):
            hit = _match(z, terms)
            # Include zero for the case of no supporting or opposing rule.
            total = hit.float() @ contrast
            strongest = hit.float()[:, None, :] * contrast.T
            channels.extend((total, strongest.amax(2).clamp_min(0.), strongest.amin(2).clamp_max(0.)))
        out = torch.stack(channels, 2)
        return out - out.mean(1, keepdim=True)

    @torch.no_grad()
    def read(self, x: Tensor) -> Tensor:
        """New rows cannot alter the vocabulary, counts or weights."""
        if not self.patterns or not len(x):
            return self.prior.new_empty(len(x), len(self.prior), self.width)
        return torch.cat([self._read(batch) for batch in x.split(BATCH)])


# ---- Keep support folds separate even when combining learned and unsupervised addresses
@dataclass
class UnionRules:
    """Combine optional rank histograms with this U-only rule family."""

    rules: RuleBook
    orbit: orbits.OrbitMemory | None
    cached: Tensor

    def tensors(self) -> list[Tensor]:
        """Count storage for rule tables and calibration designs."""
        return self.rules.tensors() + [self.cached] + ([] if self.orbit is None else self.orbit.tensors())

    def training(self, held: Tensor) -> Tensor:
        """The rule channel has no active labels and is identical across folds."""
        if self.orbit is None:
            return self.cached
        return torch.cat((self.orbit.training(held), self.cached), 2)

    def read(self, x: Tensor) -> Tensor:
        """Read the same two address families for new rows."""
        extra = self.rules.read(x)
        return extra if self.orbit is None else torch.cat((self.orbit.read(x), extra), 2)
