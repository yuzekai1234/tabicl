"""Use the exact U dictionaries with the support-only variance attenuation.

Call through measure_selective_interactions.py. Fits the common geometric
index once, an optional interaction dictionary and three calibration heads.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor

import _selective_adaptive_keys as adaptive
import _selective_compact_reader as compact
import _selective_delivery as study
from _selective_calibrated import CalibratedAnchor, _KeyPrior
from tabicl._model._anchor_fold import FoldGeometry, FoldBank, FoldReadout
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl.selective import AnchorClassifier


# ---- A fixed readout on one adaptive or frozen interaction dictionary
@dataclass
class _InteractionPrior(_KeyPrior):
    keys: adaptive.AdaptiveKeys

    @classmethod
    @torch.no_grad()
    def build(
        cls, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor, steps: int, kind: str,
    ) -> _InteractionPrior:
        """Use a fixed holdout rule for both dictionary selection and scoring."""
        index = adaptive.AdaptiveKeys.fit(x, y, c, kind)
        geo = FoldGeometry.fit(x, y, c, seed, "wide", steps, False)
        bank = FoldBank.build(geo, a, b)
        extra = index.read(a)
        k = len(a)
        rng = torch.Generator(device=y.device).manual_seed(seed + 143)
        order = torch.randperm(k, generator=rng, device=y.device)
        first, second = order.tensor_split(2)
        total = torch.bincount(y.long(), minlength=c)
        scores = a.new_empty(k, c, dtype=torch.float32)
        for source, held in ((first, second), (second, first)):
            terms = torch.cat((bank.training(held), extra), 2)
            head = FoldReadout.fit(terms[source], b[source], total, k)
            scores[held] = head.apply(terms[held])
        readout = FoldReadout.fit(torch.cat((bank.training(order[:0]), extra), 2), b, total, k)
        return cls(bank.index, geo.tree, readout, scores, order, index)


KINDS = ("pair", "union", *adaptive.KINDS)
RULES = ("variance", "input", "late")
POINTS = {"bare" + k + r: (k, r) for k in KINDS for r in RULES}
FULL = {"fullpair": "pair", "fullthird": "third"}


class InteractionReader(CalibratedAnchor):
    """Use an exact U dictionary and a variance-controlled latent residual.

    Parameters
    ----------
    model_path : str or Path
        Local classifier checkpoint.
    active_rows : int
        Number of real neural supports.
    sample_seed : int, default=17
        Draw used for active IDs, folds, and fixed-cost support fitting.
    kind : str, default="pair"
        Univariate and pair terms, their union with moments, or a family
        of adaptive keys from _selective_adaptive_keys.
    treatment : str, default="variance"
        variance for both routes, input for the latent path only and
        late for the fixed output mixture alone. Always correct the prior.
    device : str, default="cuda:0"
        Execution device.
    use_amp : bool, default=True
        Automatic mixed precision with the first column block protected.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        kind: str = "pair",
        treatment: str = "variance",
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        super().__init__(model_path, active_rows, sample_seed=sample_seed, device=device, use_amp=use_amp,
                         keys=True, moments=kind == "union", rule="off" if treatment == "late" else "dual")
        self.kind = kind
        self.treatment = treatment

    @torch.no_grad()
    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> InteractionReader:
        if (self.kind not in KINDS or self.treatment not in RULES or self.cache or self.columns
                or len(labels) - self.active_rows < 256 or self.active_rows < 2):
            raise ValueError("Use one uncached context with its disjoint omitted bank")
        self.rule = "off" if self.treatment == "late" else "dual"
        self.row_gain = 0. if self.treatment == "late" else .5
        self.blend = 0. if self.treatment == "input" else .25
        self.moments = self.kind == "union"
        if self.kind in adaptive.KINDS:
            self.row_memory = "none"
            try:
                AnchorClassifier._fit_view(self, engine, precision, x, labels, plan)
            finally:
                self.row_memory = "wide"
            ids = self.ids_
            omit = torch.ones(len(labels), device=ids.device, dtype=torch.bool)
            omit[ids] = False
            self.posterior_ = _InteractionPrior.build(
                self.support_[omit], self.labels_[omit], engine.n_classes_, self.sample_seed,
                self.support_[ids], self.labels_[ids], self.metric_steps, self.kind,
            )
        else:
            CalibratedAnchor._fit_view(self, engine, precision, x, labels, plan)
        if len(self.probes_) or self.groups_ is not None:
            raise ValueError("Unrequested probes or side inputs")
        return self

    def _message(self, x: Tensor, k: int) -> RowMessage:
        msg = AnchorClassifier._message(self, x, k)
        if self.treatment == "late":
            return msg
        return compact._Variance(msg.scores, k, msg.gain, msg.projection, msg.fold_order)


class FullInteraction(InteractionReader, study._FullEvidence):
    """Use the same interaction posterior with the original N-row deep predictor."""

    @torch.no_grad()
    def fit(self, X, y):
        """Retain the quarter partition identity for the independent measurement audit."""
        if self.kind not in FULL.values() or self.treatment != "late" or self.active_rows != len(y):
            raise ValueError("Expected an N-row comparator with a fixed output mixture")
        n = self.active_rows
        self.active_rows = (n + 3) // 4
        try:
            AnchorClassifier.fit(self, X, y)
        finally:
            self.active_rows = n
        self.partition_ = self.ids_
        self.ids_ = torch.arange(n, device=self.labels_.device)
        self.support_slots_ = self.unique_support_ = n
        self.shift_ = None
        return self


def _estimator(args: argparse.Namespace, point: str, n: int, seed: int):
    tag, fraction = study._parse(point)
    if tag in FULL:
        return FullInteraction(study.scale.OFFICIAL, n, sample_seed=seed, kind=FULL[tag], treatment="late")
    if tag in POINTS:
        kind, treatment = POINTS[tag]
        return InteractionReader(study.scale.OFFICIAL, math.ceil(n * fraction / 100),
                                 sample_seed=seed, kind=kind, treatment=treatment)
    return compact._estimator(args, point, n, seed)
