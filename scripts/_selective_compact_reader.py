"""Single-context deployment paths for sorted, branching and rank-curve lookup.

Use via measure_selective_extension.py. Each estimator prepares exactly one
family of U-only features, with a single shared K for both calibration and
the neural prediction. No model selection on held-out queries.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import Tensor

import _selective_branch_pairs as branch
import _selective_calibrated as extra
import _selective_curve as curve
import _selective_delivery as study
import _selective_sorted_memory as ordered
from _selective_signal import _strength
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl.selective import AnchorClassifier


# ---- Estimators with a single U bank
KINDS = ("tree", "paths", "routed", "combo", "composite", "fast")
RULES = {"late": "off", "resolution": "resolution", "variance": "variance", "input": "input"}
ALT = {key + suffix: (key, rule) for key in KINDS for suffix, rule in RULES.items()}
ALT["barevariance"] = ("bare", "variance")
FULL = {"full" + name: name for name in KINDS}
ORIGINAL_ESTIMATOR = study._estimator


@dataclass
class _Variance(RowMessage):
    @torch.no_grad()
    def __call__(self, hidden: Tensor) -> Tensor:
        if self.active < 2 or self.fold_order is None:
            raise ValueError("Expected two support folds and an uncached prediction")
        k = self.active
        weight = self.scores.new_empty(len(self.scores))
        for part in self.fold_order.tensor_split(2):
            weight[part] = _strength(self.scores[part])
        weight[k:] = _strength(self.scores[:k])
        return super().__call__(hidden) * weight[None, :, None]


def _memory(kind: str, x: Tensor, y: Tensor, c: int, seed: int, steps: int):
    if kind not in KINDS:
        raise ValueError("Unregistered evidence family")
    bank = base = ordered.SortedMemory.fit(x, y, c, seed)
    if kind in ("tree", "paths", "combo", "composite"):
        arm = "paths" if kind in ("paths", "composite") else "tree"
        bank = branch.PathMemory.fit(base, x, y, seed, arm=arm)
    if kind in ("routed", "combo", "composite"):
        index = curve.CurveIndex.fit(x, y, c, base.axes, seed, steps)
        bank = curve.CurveMemory(bank, index)
    return bank


class CompactReader(extra.CalibratedAnchor):
    """Execute one registered sparse reader and one K-row deep call.

    Parameters
    ----------
    model_path : str or Path
        Local classifier checkpoint.
    active_rows : int
        Number of real support rows sent into every neural block.
    sample_seed : int
        Table-specific seed used for the ordered support selection.
    kind : str
        U lookup family. The original fitted metric is named bare.
    strength : str
        off, resolution, variance or input. The last turns off output fusion.
    device : str
        Execution device.
    use_amp : bool
        If true, protect the first column block and use mixed precision after it.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        kind: str = "combo",
        strength: str = "variance",
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        super().__init__(model_path, active_rows, sample_seed=sample_seed, device=device, use_amp=use_amp,
                         keys=kind != "bare", moments=kind != "bare",
                         rule="off" if strength == "off" else "dual")
        self.kind = kind
        self.strength = strength

    @torch.no_grad()
    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> CompactReader:
        if (self.strength not in RULES.values() or self.kind not in (*KINDS, "bare")
                or self.cache or len(labels) - self.active_rows < 256 or self.active_rows < 2):
            raise ValueError("Invalid materialized posterior")
        self.row_gain = 0. if self.strength == "off" else .5
        self.blend = 0. if self.strength == "input" else .25
        self.row_memory = "wide" if self.kind == "bare" else "none"
        try:
            AnchorClassifier._fit_view(self, engine, precision, x, labels, plan)
        finally:
            self.row_memory = "wide"
        if len(self.probes_) or self.groups_ is not None:
            raise ValueError("No additional probes or columns allowed")
        if self.kind != "bare":
            ids = self.ids_
            omitted = torch.ones(len(labels), dtype=torch.bool, device=ids.device)
            omitted[ids] = False
            bank = _memory(self.kind, self.support_[omitted], self.labels_[omitted],
                           engine.n_classes_, self.sample_seed, self.metric_steps)
            self.posterior_ = ordered.SortedPrior.fit(bank, self.support_[ids], self.labels_[ids], self.sample_seed)
        return self

    def _message(self, x: Tensor, k: int) -> RowMessage:
        msg = AnchorClassifier._message(self, x, k)
        if self.strength == "off":
            return msg
        cls = _Variance if self.strength == "variance" else extra._Resolved
        return cls(msg.scores, k, msg.gain, msg.projection, msg.fold_order)


class CompleteReader(CompactReader, study._FullEvidence):
    """Jointly evaluate the original full deep path and the specified K=N/4 posterior."""

    @torch.no_grad()
    def fit(self, X, y):
        """Fit just the lightweight dictionary, then restore the original full neural context."""
        if self.strength != "off" or self.kind not in KINDS:
            raise ValueError("Only the shared quarter-budget posterior is permitted")
        return study._FullEvidence.fit(self, X, y)


def _estimator(args: argparse.Namespace, point: str, n: int, seed: int):
    key, percent = study._parse(point)
    if key in FULL:
        return CompleteReader(study.scale.OFFICIAL, n, sample_seed=seed, kind=FULL[key], strength="off")
    if key not in ALT:
        return ORIGINAL_ESTIMATOR(args, point, n, seed)
    kind, strength = ALT[key]
    return CompactReader(study.scale.OFFICIAL, math.ceil(n * percent / 100),
                         sample_seed=seed, kind=kind, strength=strength)
