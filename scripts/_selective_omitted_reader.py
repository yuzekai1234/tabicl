"""Meter an independent posterior with disjoint U or masked K+U votes.

Use via measure_selective_omitted.py. The partition, conditional axes and
tree rules match study_selective_omitted.py. Fit just one bank per fit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor

import _selective_compact_reader as compact
import _selective_delivery as study
import _selective_omitted as omitted
from _selective_calibrated import _KeyPrior
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldReadout
from tabicl._model._anchor_policy import AnchorPlan
from tabicl.selective import AnchorClassifier


# ---- Controls with the same U-side votes but a different address population
KINDS = ("complete", "smaller", "nearest", "together", "restored")
POINTS = {key + suffix: (key, rule) for key in KINDS for suffix, rule in compact.RULES.items()}
FULL = {"full" + name: name for name in KINDS}


@dataclass
class _Extras(omitted.PathExtras):
    def tensors(self) -> list[Tensor]:
        """Account for the non-overlapping storage. FoldPrior retains the trees."""
        return self.base.sorted.tensors() + [self.base.separate, *self.base.pairs]


def _restore(geometry: FoldGeometry, active: Tensor, labels: Tensor) -> _KeyPrior:
    """Reinstate the active rows except when their labels must be held out."""
    src = geometry.calibration
    x, y, c = src.x, src.y, src.memory.classes
    lookup = _Extras(omitted.PathMemory.from_tree(
        omitted.SortedMemory.fit(x, y, c, geometry.seed), geometry.tree.complete, x, y, "paths",
    ))
    bank = FoldBank.build(geometry, active, labels)
    extra = lookup.read(active)
    count = torch.bincount(y.long(), minlength=c)
    k = len(active)
    rng = torch.Generator(device=x.device).manual_seed(geometry.seed + 143)
    order = torch.randperm(k, generator=rng, device=x.device)
    first, second = order.tensor_split(2)
    scores = x.new_empty(k, c, dtype=torch.float32)
    for source, held in ((first, second), (second, first)):
        terms = torch.cat((bank.training(held), extra), 2)
        reader = FoldReadout.fit(terms[source], labels[source], count, k)
        scores[held] = reader.apply(terms[held])
    final = FoldReadout.fit(torch.cat((bank.training(order[:0]), extra), 2), labels, count, k)
    return _KeyPrior(bank.index, geometry.tree, final, scores, order, lookup)


def _posterior(
    kind: str, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor, steps: int,
) -> _KeyPrior | compact.ordered.SortedPrior:
    if kind not in KINDS:
        raise ValueError("Unknown neighborhood")
    geo = FoldGeometry.fit(x, y, c, seed, "wide", steps, False)
    if kind == "restored":
        return _restore(geo, a, b)
    mode, arm = ("complete", "tree") if kind == "smaller" else (kind, "paths")
    bank = omitted.OmittedIndex.compile(geo, mode, arm)
    return compact.ordered.SortedPrior.fit(bank, a, b, seed)


# ---- Omit all support probes from neural computation
class OmittedReader(compact.CompactReader):
    """Use the compact reader interface with one multivariate neighborhood.

    Parameters
    ----------
    model_path : str or Path
        Local frozen classifier.
    active_rows : int
        Maximum K in the deep context.
    sample_seed : int
        Partition and index seed.
    kind : str
        U-only geometry or restored votes.
    strength : str
        off, resolution, variance or input.
    device : str
        Device for all operations.
    use_amp : bool
        Respect the common mixed-precision policy.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        kind: str = "complete",
        strength: str = "resolution",
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        super().__init__(model_path, active_rows, sample_seed=sample_seed, kind=kind,
                         strength=strength, device=device, use_amp=use_amp)

    @torch.no_grad()
    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> OmittedReader:
        if (self.strength not in compact.RULES.values() or self.kind not in KINDS
                or self.cache or len(labels) - self.active_rows < 256 or self.active_rows < 2):
            raise ValueError("Invalid omitted-only or restored lookup")
        self.row_gain = 0. if self.strength == "off" else .5
        self.blend = 0. if self.strength == "input" else .25
        self.row_memory = "none"
        try:
            AnchorClassifier._fit_view(self, engine, precision, x, labels, plan)
        finally:
            self.row_memory = "wide"
        if len(self.probes_) or self.groups_ is not None or self.posterior_ is not None:
            raise ValueError("Unexpected probes or side inputs")
        ids = self.ids_
        keep = torch.ones(len(labels), dtype=torch.bool, device=ids.device)
        keep[ids] = False
        self.posterior_ = _posterior(
            self.kind, self.support_[keep], self.labels_[keep], engine.n_classes_,
            self.sample_seed, self.support_[ids], self.labels_[ids], self.metric_steps,
        )
        return self


class FullOmitted(OmittedReader, study._FullEvidence):
    """Repeat the neural computation with N keys and the same external predictor."""

    @torch.no_grad()
    def fit(self, X, y):
        """Create the same K partition before recovering N deep supports."""
        if self.strength != "off" or self.kind not in KINDS or self.active_rows != len(y):
            raise ValueError("Expected a full comparator")
        return study._FullEvidence.fit(self, X, y)


def _estimator(args: argparse.Namespace, point: str, n: int, seed: int):
    key, percent = study._parse(point)
    if key in FULL:
        return FullOmitted(study.scale.OFFICIAL, n, sample_seed=seed, kind=FULL[key], strength="off")
    if key not in POINTS:
        return compact._estimator(args, point, n, seed)
    kind, strength = POINTS[key]
    return OmittedReader(study.scale.OFFICIAL, math.ceil(n * percent / 100),
                         sample_seed=seed, kind=kind, strength=strength)
