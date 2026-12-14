"""Single-pass counterparts for the exploratory confidence and exact-key controls.

Use via the measured follow-up recipe. The long-lived fitted object retains
one posterior, a single support set and optionally a fixed set of U-only
dictionaries. No pilot calls to the neural backbone are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

import _selective_sorted_memory as ordered
import _selective_bipartite as walk
from _selective_key_memory import KeyMemory
from _selective_moments import ClassMoments, GlobalEvidence
from _selective_signal import _strength
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldPrior, FoldReadout, _unmasked
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl.selective import AnchorClassifier


# ---- No test-batch statistics, no query supervision
@dataclass
class _Resolved(RowMessage):
    @torch.no_grad()
    def __call__(self, hidden: Tensor) -> Tensor:
        if self.active < 2 or self.fold_order is None:
            raise ValueError("Expected both support folds and an uncached prediction")
        k, scores = self.active, self.scores
        weight = scores.new_empty(len(scores))
        for ids in self.fold_order.tensor_split(2):
            weight[ids] = _strength(scores[ids]).sqrt()
        weight[k:] = _strength(scores[:k]).sqrt()
        return super().__call__(hidden) * weight[None, :, None]


@dataclass
class _WalkMessage(RowMessage):
    method: str = "walk"

    @torch.no_grad()
    def __call__(self, hidden: Tensor) -> Tensor:
        return walk._write(hidden, self, self.method)


@dataclass
class _KeyPrior(FoldPrior):
    keys: KeyMemory | GlobalEvidence

    @classmethod
    @torch.no_grad()
    def compile(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, active: Tensor, labels: Tensor, steps: int,
        *, keys: bool = True, moments: bool = False,
    ) -> _KeyPrior:
        """Fit just the enlarged readout; the original one is never evaluated."""
        if len(x) < 256 or len(active) < 2:
            raise ValueError("Insufficient omitted rows or anchors")
        geo = FoldGeometry.fit(x, y, classes, seed, "wide", steps, False)
        bank = FoldBank.build(geo, active, labels)
        lookup = KeyMemory.fit(x, y, classes) if keys else None
        if moments:
            mass = torch.bincount(y.long(), minlength=classes).float()
            prior = (mass + 1.) / (len(x) + classes)
            lookup = GlobalEvidence(ClassMoments.fit(x, y, classes), prior, lookup)
        if lookup is None:
            raise ValueError("Require at least one additional channel")
        extra = lookup.read(active)
        count = torch.bincount(y.long(), minlength=classes)
        k = len(active)
        rng = torch.Generator(device=x.device).manual_seed(seed + 143)
        order = torch.randperm(k, generator=rng, device=x.device)
        first, second = order.tensor_split(2)
        scores = x.new_empty(k, classes, dtype=torch.float32)
        for source, held in ((first, second), (second, first)):
            terms = torch.cat((bank.training(held), extra), 2)
            reader = FoldReadout.fit(terms[source], labels[source], count, k)
            scores[held] = reader.apply(terms[held])
        final = FoldReadout.fit(torch.cat((bank.training(order[:0]), extra), 2), labels, count, k)
        return cls(bank.index, geo.tree, final, scores, order, lookup)

    @torch.no_grad()
    def read(self, x: Tensor, active: int = 0) -> Tensor:
        """Return the stored prefix and independently score every new query."""
        if not len(x) or active not in (0, len(self.active)) or active > len(x):
            raise ValueError("Inconsistent support count")
        if len(x) == active:
            return self.active
        q = x[active:]
        terms = torch.cat((_unmasked(self.index, self.tree, q), self.keys.read(q)), dim=2)
        logits = self.reader.apply(terms)
        return torch.cat((self.active, logits)) if active else logits

    def tensors(self) -> list[Tensor]:
        """Include all key and count storage in fitted-memory accounting."""
        return super().tensors() + self.keys.tensors()


# ---- Forward path uses the regular single-context classifier
class CalibratedAnchor(AnchorClassifier):
    """Single-view estimator for follow-up measurements.

    Parameters
    ----------
    model_path : str or Path
        Local TabICLv2 classifier checkpoint.
    active_rows : int
        Number of deep support rows, at least two for a compressed table.
    sample_seed : int, default=17
        Seed shared by all fixed ordered-ID comparisons.
    columns : bool, default=False
        Include the column groups based on the U ordering and repeated rows.
    rule : str, default="resolution"
        Use "resolution", "off", "dual", or a posterior walk in walk.VARIANTS.
    keys : bool, default=False
        Include dictionaries for selected exact single and double keys.
    moments : bool, default=False
        Include regularized linear and quadratic class statistics from omitted rows.
    sorted_only : bool, default=False
        Read only U rank windows and the requested optional channels, omitting
        metric learning, tree fits and approximate nearest-neighbor search.
    device : str, default="cuda:0"
        PyTorch device.
    use_amp : bool, default=True
        Automatic mixed precision, protecting the first column block.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        columns: bool = False,
        rule: str = "resolution",
        keys: bool = False,
        moments: bool = False,
        sorted_only: bool = False,
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        template = AnchorClassifier.from_budget(
            model_path, active_rows, sample_seed=sample_seed, device=device, use_amp=use_amp,
        )
        params = template.get_params()
        params["feature_groups"] = "repeats" if columns else "none"
        params["row_gain"] = 0. if rule == "off" else .5
        super().__init__(**params)
        self.columns = columns
        self.rule = rule
        self.keys = keys
        self.moments = moments
        self.sorted_only = sorted_only

    @classmethod
    def from_budget(cls, model_path: str | Path, active_rows: int, **kwargs) -> CalibratedAnchor:
        """Construct a single-context follow-up model using an explicit K."""
        return cls(model_path, active_rows, **kwargs)

    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> CalibratedAnchor:
        if (self.rule not in ("off", "dual", "resolution", *walk.VARIANTS) or not isinstance(self.keys, bool)
                or not isinstance(self.columns, bool) or not isinstance(self.moments, bool) or self.cache
                or not isinstance(self.sorted_only, bool)
                or (self.sorted_only and (self.columns or self.keys and not self.moments))):
            raise ValueError("Use one of the registered uncached variants")
        self.row_gain = 0. if self.rule == "off" else .5
        self.feature_groups = "repeats" if self.columns else "none"
        if not (self.keys or self.moments or self.sorted_only) or len(labels) <= self.active_rows:
            return super()._fit_view(engine, precision, x, labels, plan)
        # Shape checks and sample selection precede our alternate posterior.
        # Avoid fitting both the standard and the expanded score readers.
        self.row_memory = "none"
        try:
            super()._fit_view(engine, precision, x, labels, plan)
        finally:
            self.row_memory = "wide"
        if len(self.probes_):
            raise ValueError("No probes allowed")
        ids = self.ids_
        keep = torch.ones(len(labels), dtype=torch.bool, device=ids.device)
        keep[ids] = False
        if self.sorted_only:
            bank = ordered.SortedMemory.fit(
                self.support_[keep], self.labels_[keep], engine.n_classes_, self.sample_seed,
                moments=self.moments, keys=self.keys,
            )
            self.posterior_ = ordered.SortedPrior.fit(bank, self.support_[ids], self.labels_[ids], self.sample_seed)
            return self
        self.posterior_ = _KeyPrior.compile(
            self.support_[keep], self.labels_[keep], engine.n_classes_, self.sample_seed,
            self.support_[ids], self.labels_[ids], self.metric_steps, keys=self.keys, moments=self.moments,
        )
        return self

    def _message(self, x: Tensor, k: int) -> RowMessage | None:
        msg = super()._message(x, k)
        if msg is not None and self.rule in walk.VARIANTS:
            return _WalkMessage(msg.scores, k, msg.gain, msg.projection, msg.fold_order, self.rule)
        if self.rule != "resolution" or msg is None:
            return msg
        return _Resolved(msg.scores, k, msg.gain, msg.projection, msg.fold_order)
