"""Support-only rank multiplicity dictionaries with two-fold calibration.

Use via measure_selective_augmented.py. The baseline and all new address
families see identical support features and splits. The active-only control
affects only the new dictionary. A held label cannot reach its own readout.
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
import _selective_orbits as orbits
from _selective_key_memory import KeyMemory
from _selective_moments import ClassMoments, GlobalEvidence
from _selective_calibrated import _KeyPrior
from tabicl._model._anchor_fold import FoldBank, FoldGeometry, FoldReadout, _unmasked
from tabicl._model._anchor_policy import AnchorPlan
from tabicl.selective import AnchorClassifier


# ---- Register only the new families
KINDS = ("orbit", "scrambled", "visible", "plainorbit")
POINTS = {key + suffix: (key, rule) for key in KINDS for suffix, rule in compact.RULES.items()}
FULL = {"fullorbit": "orbit"}


@dataclass
class _RelPrior(_KeyPrior):
    cells: orbits.OrbitMemory

    def tensors(self) -> list[Tensor]:
        """Account for all retained support statistics."""
        return super().tensors() + self.cells.tensors()

    @torch.no_grad()
    def read(self, x: Tensor, active: int = 0) -> Tensor:
        """Compute query-independent features using bounded memory batches."""
        if not len(x) or active not in (0, len(self.active)) or active > len(x):
            raise ValueError("Inconsistent support count")
        if len(x) == active:
            return self.active
        out = [self.active] if active else []
        for q in x[active:].split(32768):
            terms = torch.cat((_unmasked(self.index, self.tree, q), self.keys.read(q), self.cells.read(q)), 2)
            out.append(self.reader.apply(terms))
        return torch.cat(out)


def _fit_cells(kind: str, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor) -> orbits.OrbitMemory:
    return orbits.OrbitMemory.fit(torch.cat((x, a)), torch.cat((y, b)), c, len(a), seed,
                                  scramble=kind == "scrambled", active_only=kind == "visible")


@torch.no_grad()
def _posterior(
    kind: str, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor, steps: int,
) -> _RelPrior:
    if kind not in KINDS:
        raise ValueError("Unknown address family")
    geo = FoldGeometry.fit(x, y, c, seed, "none" if kind.startswith("plain") else "wide", steps, False)
    bank = FoldBank.build(geo, a, b)
    count = torch.bincount(y.long(), minlength=c)
    prior = (count.float() + 1.) / (len(x) + c)
    lookup = GlobalEvidence(ClassMoments.fit(x, y, c), prior, KeyMemory.fit(x, y, c))
    extra = lookup.read(a)
    cells = _fit_cells(kind, x, y, c, seed, a, b)
    k = len(a)
    rng = torch.Generator(device=x.device).manual_seed(seed + 143)
    order = torch.randperm(k, generator=rng, device=x.device)
    first, second = order.tensor_split(2)
    scores = x.new_empty(k, c, dtype=torch.float32)

    def features(held: Tensor) -> Tensor:
        return torch.cat((bank.training(held), extra, cells.training(held)), 2)

    for source, held in ((first, second), (second, first)):
        terms = features(held)
        reader = FoldReadout.fit(terms[source], b[source], count, k)
        scores[held] = reader.apply(terms[held])
    final = FoldReadout.fit(features(order[:0]), b, count, k)
    return _RelPrior(bank.index, geo.tree, final, scores, order, lookup, cells)


# ---- Omit all support probes from neural computation
class AugmentedReader(compact.CompactReader):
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
        Address family on top of the union baseline.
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
        kind: str = "orbit",
        strength: str = "resolution",
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        super().__init__(model_path, active_rows, sample_seed=sample_seed, kind=kind,
                         strength=strength, device=device, use_amp=use_amp)

    @torch.no_grad()
    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> AugmentedReader:
        if (self.strength not in compact.RULES.values() or self.kind not in KINDS
                or self.cache or len(labels) - self.active_rows < 256 or self.active_rows < 2):
            raise ValueError("Invalid histogram augmentation")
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


class FullAugmented(AugmentedReader, study._FullEvidence):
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
        return FullAugmented(study.scale.OFFICIAL, n, sample_seed=seed, kind=FULL[key], strength="off")
    if key not in POINTS:
        return compact._estimator(args, point, n, seed)
    kind, strength = POINTS[key]
    return AugmentedReader(study.scale.OFFICIAL, math.ceil(n * percent / 100),
                         sample_seed=seed, kind=kind, strength=strength)
