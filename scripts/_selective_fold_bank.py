"""Cross-fit K logits with one fixed, support-only dictionary.

Use with study_selective_fold_bank.py. One search returns up to 96 distinct
candidate keys per active row. Each virtual fold drops its label mass from
those keys, exact repeats and the ordered prefix. Feature locations are
unlabeled and shared. Calibration folds never create more neural contexts.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_crossfit import Geometry, _calibrate
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_equality import equality_group
from tabicl._model._anchor_exclusion import rank_without_self
from tabicl._model._anchor_index import _code


# ---- A shared inverted file, rank order and dictionary
SCALES = (1, 4, 16, 64)
WIDTHS = (2, 8, 32, 128)


def _neighbors(near: Tensor, own: Tensor, kept: Tensor, mass: Tensor) -> Tensor:
    """Skip fully masked keys. Never transport the row's own vote."""
    c = kept.size(1)
    result = []
    for rows, key, truth in zip(near.split(4096), own.split(4096), kept.split(4096)):
        counts = mass[rows] - truth[:, None] * (rows == key[:, None])[..., None]
        size = counts.sum(2)
        ranks = (size > 0).cumsum(1)
        votes = counts / size.clamp_min(1.)[..., None]
        channels = []
        for rank in SCALES:
            term = (votes * (ranks <= rank)[..., None]).sum(1)
            channels.append(_center((term + 1. / c).log()))
        result.append(torch.stack(channels, dim=2))
    return torch.cat(result)


@dataclass
class FoldBank:
    """Only the counts vary between folds, all key locations remain fixed."""

    geometry: Geometry
    index: DistinctIndex
    x: Tensor
    y: Tensor
    near: Tensor
    left: Tensor
    tree: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, geometry: Geometry, x: Tensor, y: Tensor, limit: int = 96) -> FoldBank:
        """Fit the sole production bank to U and K, and address K once."""
        g = geometry.calibration
        if x.ndim != 2 or y.shape != (len(x),) or limit < 65 or len(x) < 2:
            raise ValueError("Expected all K supports and at least 65 candidate slots")
        z, labels = torch.cat((g.x, x)), torch.cat((g.y, y))
        rows = torch.arange(len(z), device=z.device)
        index = DistinctIndex.build(
            replace(g, x=z, y=labels, visible=rows), geometry.order, "unique",
            geometry.seed, False, inverted_min_keys=1,
        )
        raw = index.mapping.apply(x)
        near = index.inverted.search(raw, limit, 16)
        windows = index.windows
        selected = x[:, list(windows.columns)]
        code = _code(windows.order, selected) if windows.order is not None else selected.T.contiguous()
        left = torch.searchsorted(windows.values, code)[0]
        tree = cls._tree(geometry, x)
        return cls(geometry, index, x, y, near, left, tree)

    @staticmethod
    def _tree(geometry: Geometry, x: Tensor) -> Tensor:
        if geometry.tree is None:
            return x.new_empty(len(x), geometry.calibration.memory.classes, 0)
        return torch.stack(list(geometry.tree.terms(x).values()), 2)

    @torch.no_grad()
    def training(self, held: Tensor) -> Tensor:
        """Read K against U and the visible K labels; every row also excludes itself."""
        keys = self.index.tied
        own = keys.inverse[-len(self.y):]
        c = keys.full.size(1)
        hot = F.one_hot(self.y.long(), c).float()
        mass = (keys.full * keys.mass[:, None]).round()
        windows = self.index.windows
        if len(held):
            drop = hot[held]
            mass.index_add_(0, own[held], -drop)
            # Windows always include entire ties. Removing all votes at the
            # first position of their tie preserves every boundary sum.
            uncount = torch.zeros_like(windows.prefix)
            uncount.index_add_(0, self.left[held] + 1, drop)
            windows = replace(windows, prefix=windows.prefix - uncount.cumsum(0))
            hot[held] = 0
        pools = _neighbors(self.near, own, hot, mass)
        local = rank_without_self(windows, self.x, hot)
        exact = equality_group(mass[own] - hot, "label")[..., :2]
        return torch.cat((pools, local, exact, self.tree), 2)

    @torch.no_grad()
    def predict(self, query: Tensor) -> Tensor:
        """Query the same unmasked dictionary with no calibration labels from Q."""
        c = self.index.tied.full.size(1)
        terms = self.index.terms(query, query.new_zeros(len(query), c))
        keys = [f"pool{n}" for n in SCALES] + [f"pair{n}" for n in WIDTHS] + ["exact1", "exact16"]
        return torch.cat((torch.stack([terms[k] for k in keys], dim=2), self._tree(self.geometry, query)), 2)


# ---- Folds change only the posterior features before neural prediction
RULES = ("original", "pairedall", "masked", "four", "eight", "strong", "mean", "disjoint")


@torch.no_grad()
def variants(geometry: Geometry, target: Tensor, labels: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Calibrate on visible K inside each fold. Use all K only for Q."""
    k, device = len(labels), target.device
    if not 8 <= k < len(target):
        raise ValueError("Need at least eight active examples and one query")
    bank = FoldBank.build(geometry, target[:k], labels)
    g = geometry.calibration
    total = torch.bincount(g.y.long(), minlength=g.memory.classes)
    rows = torch.arange(len(target), device=device)
    ids, query = rows[:k], rows[k:]
    rng = torch.Generator(device=device).manual_seed(geometry.seed + 143)
    order = torch.randperm(k, generator=rng, device=device)
    active = bank.training(ids[:0])
    external = bank.predict(target[k:])
    design = torch.cat((active, external))
    final = _calibrate(design, labels, total, ids, query)
    for cuts, name in [(2, "masked"), (4, "four"), (8, "eight")]:
        scores = target.new_empty(k, len(total))
        partitions = order.tensor_split(cuts)
        if cuts == 2:
            strong = torch.empty_like(scores)
            only = torch.empty_like(scores)
            mean = torch.zeros_like(final)
            disjoint = bank.training(ids)
        for idx, held in enumerate(partitions):
            source = torch.cat(partitions[:idx] + partitions[idx + 1:])
            inside = bank.training(held)
            if cuts == 2:
                predict = torch.cat((held, query))
                out = _calibrate(torch.cat((inside, external)), labels, total, source, predict)
                scores[held] = out[:len(held)]
                mean += .5 * out[len(held):]
                strong[held] = _calibrate(inside, labels, total, source, held, 240.)
                only[held] = _calibrate(disjoint, labels, total, source, held)
            else:
                scores[held] = _calibrate(inside, labels, total, source, held)
        yield name, torch.cat((scores, final))
        if cuts == 2:
            yield "strong", torch.cat((strong, final))
            yield "mean", torch.cat((scores, mean))
            yield "disjoint", torch.cat((only, final))
