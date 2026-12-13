"""Small class histograms along support-estimated conditional residual axes.

Fit one standardized precision matrix on U. Its columns represent, up to
diagonal scaling, the residual of regressing each coordinate on the rest.
Compare with an axis-aligned dictionary. Use via study_selective_contrasts.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


# ---- Zero-diagonal linear predictions and fixed-width quantile bins
RESOLUTION = 256
LEVELS = (16, 64, 256)
TOP = 4
SUBSAMPLE = 32768
PRIOR = 8.


def _directions(x: Tensor, reg: float = 1.e-6) -> tuple[Tensor, Tensor, Tensor]:
    if x.ndim != 2 or not len(x) or not x.size(1) or reg <= 0.:
        raise ValueError("Require finite-width training observations and a positive ridge")
    h = x.double()
    loc = h.mean(0)
    scale = h.std(0, correction=0).clamp_min(1.e-8)
    z = (h - loc) / scale
    gram = z.T @ z / len(z)
    gram.diagonal().add_(reg)
    prec = torch.linalg.inv_ex(gram).inverse
    return loc, scale, prec / prec.diagonal()


def _cuts(x: Tensor, bins: int) -> Tensor:
    """Empirical upper quantile bounds, allowing empty intervals for ties."""
    at = torch.arange(1, bins, device=x.device) * x.size(1) // bins
    return x.sort().values[:, (at - 1).clamp_min(0)].contiguous()


def _counts(ids: Tensor, y: Tensor, classes: int, bins: int) -> Tensor:
    joint = ids * classes + y.long()
    out = torch.zeros(len(ids), bins * classes, device=ids.device, dtype=torch.float32)
    out.scatter_add_(1, joint, torch.ones_like(joint, dtype=torch.float32))
    return out.reshape(len(ids), bins, classes)


def _gains(z: Tensor, y: Tensor, classes: int) -> Tensor:
    """Drop the observed row from its own histogram and prior when screening."""
    n = len(z)
    hist = torch.bincount(y.long(), minlength=classes).float()
    prior = hist[y.long()] / (n - 1 + classes)
    scores = []
    for cols in z.T.split(32):
        values = cols.contiguous()
        ids = torch.searchsorted(_cuts(values, 64), values)
        mass = _counts(ids, y, classes, 64)
        positive = mass.flatten(1).gather(1, ids * classes + y.long()) - 1.
        total = mass.sum(2).gather(1, ids) - 1.
        p = (positive + PRIOR * prior) / (total + PRIOR)
        scores.append((p.log() - prior.log()).mean(1))
    return torch.cat(scores)


@dataclass
class Histogram:
    """Compressed multiscale class counts over four learned directions."""

    origin: Tensor
    scale: Tensor
    directions: Tensor
    edges: Tensor
    cells: Tensor
    prior: Tensor
    selected: Tensor
    gains: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, seed: int, kind: str) -> Histogram:
        """Read U once into the final address counts after U-only screening."""
        if (x.ndim != 2 or y.shape != (len(x),) or len(x) < RESOLUTION or not 2 <= classes <= 10
                or x.size(1) < 1 or kind not in ("original", "conditional", "mixed")):
            raise ValueError("Invalid training observations or projection family")
        n, d = x.shape
        with torch.autocast(x.device.type, enabled=False):
            origin, scale, conditional = _directions(x)
            raw = torch.eye(d, dtype=torch.float64, device=x.device)
            directions = dict(original=raw, conditional=conditional, mixed=torch.cat((raw, conditional), 1))[kind]
            if n > SUBSAMPLE:
                gen = torch.Generator(device=x.device).manual_seed(seed + 1983)
                ids = torch.randperm(n, generator=gen, device=x.device)[:SUBSAMPLE]
            else:
                ids = torch.arange(n, device=x.device)
            gains = _gains(((x[ids].double() - origin) / scale) @ directions, y[ids], classes)
            selected = gains.argsort(descending=True, stable=True)[:TOP].clone()
            coeff = directions.index_select(1, selected)
            values = _project(x, origin, scale, coeff)
            edges = _cuts(values, RESOLUTION)
            codes = torch.searchsorted(edges, values)
            mass = _counts(codes, y, classes, RESOLUTION)
            prior = (mass[0].sum(0) + 1.) / (n + classes)
            levels = []
            for bins in LEVELS:
                table = mass.view(len(mass), bins, RESOLUTION // bins, classes).sum(2)
                terms = torch.log1p(table / (PRIOR * prior))
                levels.append((terms - terms.mean(2, keepdim=True)).repeat_interleave(RESOLUTION // bins, dim=1))
            return cls(origin, scale, coeff, edges, torch.stack(levels, -1), prior, selected, gains)

    @property
    def width(self) -> int:
        """Return the count of evidence channels per class."""
        return len(self.edges) * len(LEVELS)

    def tensors(self) -> list[Tensor]:
        """Return all persistent tensors, independent of support count."""
        return list(vars(self).values())

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Never compare any query with another query."""
        if target.ndim != 2 or not len(target) or target.size(1) != self.origin.numel():
            raise ValueError("Require a non-empty compatible query")
        with torch.autocast(target.device.type, enabled=False):
            output = self.prior.new_empty(len(target), len(self.prior), self.width)
            axes = torch.arange(len(self.edges), device=self.edges.device)[:, None]
            for x, dest in zip(target.split(SUBSAMPLE), output.split(SUBSAMPLE)):
                z = _project(x, self.origin, self.scale, self.directions)
                code = torch.searchsorted(self.edges, z)
                terms = self.cells[axes, code]
                dest.copy_(terms.permute(1, 2, 0, 3).flatten(2))
            return output


def _project(x: Tensor, loc: Tensor, scale: Tensor, directions: Tensor) -> Tensor:
    # A fixed reduction over features keeps a duplicate exactly on the
    # same side of a boundary even if the query batch has a different size.
    out = directions.new_empty(directions.size(1), len(x))
    for block, dest in zip(x.split(SUBSAMPLE), out.split(SUBSAMPLE, dim=1)):
        z = (block.double() - loc) / scale
        for j, axis in enumerate(directions.T):
            dest[j].copy_((z * axis).sum(1))
    return out
