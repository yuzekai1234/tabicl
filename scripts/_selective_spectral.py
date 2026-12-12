"""Small global linear and random Fourier statistics fitted only on omitted examples.

Use study_selective_spectral.py. The Fourier map follows Rahimi and Recht,
Random Features for Large-Scale Kernel Machines (2007). It only changes
the cheap source of the write. Every neural arm sees the original K rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_fold import FoldBank, FoldReadout


# ---- Add two global shrinkage levels per feature map.
RIDGE = (.03, .5)
RULES = ("linear", "fourier", "joint", "local", "bare", "permuted")


@dataclass
class _Map:
    scale: Tensor
    frequencies: Tensor | None

    @classmethod
    def make(cls, precision: Tensor, seed: int, rank: int) -> _Map:
        """Use a diagonal metric estimated on U for all frequencies."""
        if precision.ndim != 1 or not len(precision) or rank < 0 or rank % 4:
            raise ValueError("Expected diagonal features and a multiple of four")
        scale = (precision / precision.sum().clamp_min(1e-6)).sqrt()
        if not rank:
            return cls(scale, None)
        g = torch.Generator(device=precision.device).manual_seed(seed + 341)
        noise = torch.randn(len(scale), rank // 2, generator=g, device=precision.device)
        omega = noise * noise.new_tensor([.75, 2.]).repeat(rank // 4)
        return cls(scale, omega)

    def apply(self, values: Tensor) -> Tensor:
        """Use both sine and cosine for each frequency and remove the constant cosine offset."""
        x = values * self.scale
        if self.frequencies is None:
            return x
        t = x @ self.frequencies
        return torch.cat((t.cos() - 1., t.sin()), 1) / math.sqrt(t.size(1))


@dataclass
class _Stats:
    mapping: _Map
    weights: Tensor
    center: Tensor
    prior: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, source: Tensor, labels: Tensor, classes: int, mapping: _Map, block: int = 8192,
    ) -> _Stats:
        """Stream first and second moments, never cross-multiply all rows against K."""
        if (block < 1 or classes < 2 or not len(source) or source.ndim != 2 or labels.shape != source.shape[:1]
                or source.size(1) != len(mapping.scale)):
            raise ValueError("Invalid global memory source")
        m = source.size(1) if mapping.frequencies is None else 2 * mapping.frequencies.size(1)
        gram = source.new_zeros(m, m)
        rhs = source.new_zeros(m, classes)
        mean = source.new_zeros(m)
        counts = source.new_zeros(classes)
        for x, y in zip(source.split(block), labels.split(block)):
            phi = mapping.apply(x)
            hot = F.one_hot(y.long(), classes).float()
            gram.addmm_(phi.T, phi)
            rhs.addmm_(phi.T, hot)
            mean += phi.sum(0)
            counts += hot.sum(0)
        mean /= len(source)
        gram -= len(source) * torch.outer(mean, mean)
        rhs -= torch.outer(mean, counts)
        penalty = gram.diagonal().mean().clamp_min(.0001 * len(source) / m)
        eye = torch.eye(m, device=source.device)
        weights = [torch.linalg.solve_ex(gram + scale * penalty * eye, rhs).result for scale in RIDGE]
        return cls(mapping, torch.cat(weights, 1), mean, counts / len(source))

    @torch.no_grad()
    def read(self, values: Tensor, block: int = 8192) -> Tensor:
        """Convert centered class fits to bounded first-order log probability shifts."""
        prior = self.prior.clamp_min(.03)
        output = []
        for x in values.split(block):
            delta = (self.mapping.apply(x) - self.center) @ self.weights
            scaled = delta.view(len(x), len(RIDGE), -1) / prior
            output.append(_center(scaled.clamp(-12., 12.)).transpose(1, 2))
        return torch.cat(output)


# ---- Calibration folds and all native channels are identical to the primary study.
def _augment(key: str, base: Tensor, global_terms: Tensor) -> Tensor:
    if key == "bare":
        return global_terms[..., :4]
    if key == "local":
        return torch.cat((base[..., :10], global_terms[..., :4]), 2)
    columns = {"linear": slice(0, 2), "fourier": slice(2, 4), "joint": slice(0, 4), "permuted": slice(4, 8)}
    return torch.cat((base, global_terms[..., columns[key]]), 2)


@torch.no_grad()
def _scores(bank: FoldBank, order: Tensor, query: Tensor, rank: int = 256) -> dict[str, Tensor]:
    source = bank.geometry.calibration
    memory = source.memory
    k, c, seed = len(order), memory.classes, bank.geometry.seed
    if (len(bank.x) != k or rank < 4 or not len(query) or bank.tree.shape != (k, c, 3)):
        raise ValueError("Expected a complete K-fold bank and a nonempty query")
    x = memory.bank
    target = source.normalize(torch.cat((bank.x, query)))
    rng = torch.Generator(device=x.device).manual_seed(seed + 593)
    wrong = source.y[torch.randperm(len(x), device=x.device, generator=rng)]
    # Only the new global channel is permuted. Retain original metric and IDs.
    inputs = []
    for y in (source.y, wrong):
        for width in (0, rank):
            mapping = _Map.make(memory.precision, seed, width)
            inputs.append(_Stats.fit(x, y, c, mapping).read(target))
    global_terms = torch.cat(inputs, 2)
    out = {key: x.new_empty((len(target), c)) for key in RULES}
    count = torch.bincount(source.y.long(), minlength=c)
    first, second = order.tensor_split(2)
    for visible, held in ((first, second), (second, first)):
        base = bank.training(held)
        for key in RULES:
            terms = _augment(key, base, global_terms[:k])
            fit = FoldReadout.fit(terms[visible], bank.y[visible], count, k)
            out[key][held] = fit.apply(terms[held])
    base = torch.cat((bank.training(order[:0]), bank.predict(query)), 0)
    for key in RULES:
        terms = _augment(key, base, global_terms)
        out[key][k:] = FoldReadout.fit(terms[:k], bank.y, count, k).apply(terms[k:])
    return out
