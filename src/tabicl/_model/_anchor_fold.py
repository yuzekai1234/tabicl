"""Cross-fit K logits with one fixed, support-only dictionary.

One search returns up to 96 distinct candidate keys per active row. Each virtual fold drops its label mass from
those keys, exact repeats and the ordered prefix. Feature locations are
unlabeled and shared. Calibration folds never create more neural contexts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import RetrievalCalibration, _center
from ._anchor_distinct import DistinctIndex, LeafMemory
from ._anchor_equality import equality_group
from ._anchor_exact import KeyMemory
from ._anchor_exclusion import rank_without_self
from ._anchor_index import _code
from ._anchor_metric import SupportMap
from ._anchor_discriminant import ClassMoments, GlobalEvidence
from ._anchor_order import ConditionalOrder
from ._axis_regions import column_scale_gain
from ._metric import MetricMemory


@dataclass
class FoldGeometry:
    """A common partition fitted on every omitted row."""

    calibration: RetrievalCalibration
    order: ConditionalOrder
    tree: LeafMemory | None
    seed: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, c: int, seed: int, budget: str, steps: int, fused: bool,
    ) -> FoldGeometry:
        """Train the geometry before revealing any active examples or labels."""
        rows = torch.arange(len(x), device=x.device)
        mapping = SupportMap.fit(x, "hybrid")
        memory = MetricMemory.fit(mapping.apply(x), y, c, seed, steps=steps)
        first = int(column_scale_gain(x, y, c, seed)[1].argmax())
        order = ConditionalOrder.fit(x, y, c, seed, first)
        source = RetrievalCalibration(memory, rows, first, rows[:0], x, y, mapping)
        tree = None
        if budget != "none":
            tree = LeafMemory.fit(source, seed, budget, False, x.is_cuda, fused_histogram=fused)
        return cls(source, order, tree, seed)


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

    geometry: FoldGeometry
    index: DistinctIndex
    x: Tensor
    y: Tensor
    near: Tensor
    left: Tensor
    tree: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, geometry: FoldGeometry, x: Tensor, y: Tensor, limit: int = 96) -> FoldBank:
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
    def _tree(geometry: FoldGeometry, x: Tensor) -> Tensor:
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
        """Read the unmasked bank for the external query."""
        return _unmasked(self.index, self.geometry.tree, query)


def _unmasked(index: DistinctIndex, tree: LeafMemory | None, query: Tensor) -> Tensor:
    c = index.tied.full.size(1)
    terms = index.terms(query, query.new_zeros(len(query), c))
    keys = [f"pool{n}" for n in SCALES] + [f"pair{n}" for n in WIDTHS] + ["exact1", "exact16"]
    values = [terms[k] for k in keys]
    if tree is not None:
        values.extend(tree.terms(query).values())
    return torch.stack(values, dim=2)


# ---- Local multinomial calibration on visible K only
@dataclass
class FoldReadout:
    """Fitted class offsets and one channel weight shared by all classes."""

    mean: Tensor
    offset: Tensor
    weight: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, terms: Tensor, labels: Tensor, u_count: Tensor, k: int, penalty: float = 24.,
    ) -> FoldReadout:
        """Estimate a probability map from the labeled part of K; no query design is required."""
        c = len(u_count)
        if (terms.ndim != 3 or terms.shape[:2] != (len(labels), c) or not 1 <= len(labels) <= k
                or labels.ndim != 1 or penalty <= 0):
            raise ValueError("Expected one design per visible K label and a positive penalty")
        labels = labels.long()
        counts = torch.bincount(labels, minlength=c)
        # The training fold is a sample from K. Account for fixed class
        # quotas using only this sample and the complete omitted labels.
        total = u_count.float() + counts.float() * (k / len(labels))
        importance = (total / counts.clamp_min(1))[labels]
        importance = importance / importance.mean()
        mean = terms.mean(0)
        basis = torch.eye(c, device=terms.device) - 1. / c
        x = torch.cat((basis.expand(len(labels), -1, -1), terms - mean), dim=2)
        offset = _center((total + 1.).log())
        weight = _newton(x, labels, offset, importance, penalty)
        return cls(mean, offset + basis @ weight[:c], weight[c:])

    def apply(self, terms: Tensor) -> Tensor:
        """Apply the trained map independently to each row."""
        return _center(self.offset + (terms - self.mean) @ self.weight)


def _newton(x: Tensor, labels: Tensor, offset: Tensor, importance: Tensor, penalty: float) -> Tensor:
    """Six ridge Newton steps with class propensity weights and a batched line search."""
    p = x.size(2)
    target = F.one_hot(labels, len(offset)).float()
    z = offset.expand(len(labels), -1)
    w = x.new_zeros(p)
    ridge = torch.eye(p, device=x.device) * penalty
    fractions = x.new_tensor([1., .5, .25, .125, 0.])
    for _ in range(6):
        prob = (z + x @ w).softmax(1)
        error = (prob - target) * importance[:, None]
        grad = torch.einsum("ncp,nc->p", x, error) + penalty * w
        centered = x - (prob[..., None] * x).sum(1, keepdim=True)
        hess = centered.flatten(0, 1).T @ (centered * (prob * importance[:, None])[..., None]).flatten(0, 1)
        step = torch.linalg.solve_ex(hess + ridge, grad).result
        options = w[:, None] - step[:, None] * fractions
        logp = (z[..., None] + x @ options).log_softmax(1)
        loss = -(logp * (target * importance[:, None])[..., None]).sum((0, 1))
        loss += .5 * penalty * options.square().sum(0)
        w = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return w


@dataclass
class FoldPrior:
    """Two calibration folds for K and a single complete address book for queries.

    Every real support remains a neighbor candidate. For the held-out half of K,
    hide its labels both when computing features for that half and when fitting
    the regression on the other half. For queries restore every vote and fit on
    all K, with every active example's own vote removed in its calibration row.
    """

    index: DistinctIndex
    tree: LeafMemory | None
    reader: FoldReadout
    active: Tensor
    order: Tensor
    dictionary: KeyMemory | GlobalEvidence | None = field(default=None, kw_only=True)

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        seed: int,
        budget: str,
        steps: int,
        anchors: tuple[Tensor, Tensor],
        fused_histogram: bool = False,
        *,
        exact_pairs: bool = False,
        class_moments: bool = False,
    ) -> FoldPrior:
        """Build one address map; folded feature lookup is needed only at fit time."""
        features, labels = anchors
        if len(x) < 256 or y.shape != (len(x),) or len(labels) < 2:
            raise ValueError("Need 256 omitted examples and at least two active anchors")
        geo = FoldGeometry.fit(x, y, classes, seed, budget, steps, fused_histogram)
        bank = FoldBank.build(geo, features, labels)
        count = torch.bincount(y.long(), minlength=classes)
        dictionary = KeyMemory.fit(x, y, classes) if exact_pairs else None
        if class_moments:
            prior = (count.float() + 1.) / (len(y) + classes)
            dictionary = GlobalEvidence(ClassMoments.fit(x, y, classes), prior, dictionary)
        extra = dictionary.read(features) if dictionary is not None else None

        def design(held: Tensor) -> Tensor:
            terms = bank.training(held)
            return torch.cat((terms, extra), 2) if extra is not None else terms

        k = len(labels)
        rng = torch.Generator(device=x.device).manual_seed(seed + 143)
        order = torch.randperm(k, generator=rng, device=x.device)
        first, second = order.tensor_split(2)
        scores = x.new_empty(k, classes, dtype=torch.float32)
        for source, held in ((first, second), (second, first)):
            terms = design(held)
            reader = FoldReadout.fit(terms[source], labels[source], count, k)
            scores[held] = reader.apply(terms[held])
        final = FoldReadout.fit(design(order[:0]), labels, count, k)
        return cls(bank.index, geo.tree, final, scores, order, dictionary=dictionary)

    @torch.no_grad()
    def read(self, x: Tensor, active: int = 0) -> Tensor:
        """Return stored cross-fitted scores for the active prefix and query the rest independently."""
        if not len(x) or active not in (0, len(self.active)) or active > len(x):
            raise ValueError("Expected the entire ordered K prefix or queries alone")
        if active == len(x):
            return self.active
        terms = _unmasked(self.index, self.tree, x[active:])
        if self.dictionary is not None:
            terms = torch.cat((terms, self.dictionary.read(x[active:])), 2)
        values = self.reader.apply(terms)
        return torch.cat((self.active, values)) if active else values

    def tensors(self) -> list[Tensor]:
        """Account for the address dictionary, K scores, tree and final readout."""
        tensors = self.index.tensors() + [self.active, self.order, self.reader.mean, self.reader.offset, self.reader.weight]
        if self.tree is not None:
            tensors.extend(self.tree.tensors())
        if self.dictionary is not None:
            tensors.extend(self.dictionary.tensors())
        return tensors
