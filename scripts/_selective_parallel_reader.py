"""Isolate the cost of U-side trees and supervised multivariate geometry.

Use measure_selective_parallel.py. Parallel schedules submit the same tree
as the serial baseline, then fit the index and global statistics before
waiting on its output. No data, activations or parameters cross models.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import Tensor

import _selective_omitted_reader as reach
import _selective_overlap as overlap
from _selective_calibrated import _KeyPrior
from _selective_key_memory import KeyMemory
from _selective_moments import GlobalEvidence, ClassMoments
from _selective_sorted_memory import SortedMemory, SortedPrior
from tabicl._model._anchor_fold import FoldGeometry, FoldBank, FoldReadout
from tabicl._model._anchor_policy import AnchorPlan
from tabicl.selective import AnchorClassifier


# ---- Keep feature transforms, K, and every held-out mask unchanged
study, compact = reach.study, reach.compact
DISJOINT = ("sparse", "isotropic")
SHARED = ("vector", "uniform", "overlap", "fused")
KINDS = (*DISJOINT, *SHARED)
POINTS = {key + suffix: (key, rule) for key in KINDS for suffix, rule in compact.RULES.items()}
FULL = {"full" + kind: kind for kind in ("vector", "sparse", "uniform", "isotropic")}


def _start(x: Tensor, y: Tensor, c: int, seed: int, fused: bool) -> tuple:
    if not x.is_cuda:
        if fused:
            raise ValueError("Fused histograms require CUDA")
        return None, overlap._fit_tree(x, y, c, seed, "wide", False)
    stream = torch.cuda.Stream(device=x.device)
    stream.wait_stream(torch.cuda.current_stream(x.device))
    for data in (x, y):
        data.record_stream(stream)
    with torch.cuda.stream(stream):
        return stream, overlap._fit_tree(x, y, c, seed, "wide", fused)


def _finish(bank: FoldBank, stream: torch.cuda.Stream | None, tree) -> None:
    if stream is not None:
        receiver = torch.cuda.current_stream(bank.x.device)
        receiver.wait_stream(stream)
        for tensor in tree.tensors():
            tensor.record_stream(receiver)
    bank.geometry.tree = tree
    bank.tree = bank._tree(bank.geometry, bank.x)


@torch.no_grad()
def _fit(
    kind: str, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor, steps: int,
) -> _KeyPrior | SortedPrior:
    if kind not in KINDS or len(a) < 2 or len(x) < 256:
        raise ValueError("Invalid shallow model or split")
    pending = _start(x, y, c, seed, kind == "fused") if kind in ("overlap", "fused") else None
    steps = 0 if kind in ("isotropic", "uniform") else steps
    geo = FoldGeometry.fit(x, y, c, seed, "none", steps, False)
    if kind in DISJOINT:
        base = SortedMemory.fit(x, y, c, seed)
        index = reach.omitted._index(geo.calibration, geo.order, seed)
        return SortedPrior.fit(reach.omitted.OmittedIndex(base, index), a, b, seed)

    bank = FoldBank.build(geo, a, b)
    count = torch.bincount(y.long(), minlength=c)
    prior = (count.float() + 1.) / (len(x) + c)
    memory = GlobalEvidence(ClassMoments.fit(x, y, c), prior, KeyMemory.fit(x, y, c))
    extra = memory.read(a)
    if pending is not None:
        _finish(bank, *pending)

    k = len(a)
    rng = torch.Generator(device=x.device).manual_seed(seed + 143)
    order = torch.randperm(k, generator=rng, device=x.device)
    first, second = order.tensor_split(2)
    scores = x.new_empty(k, c, dtype=torch.float32)
    for source, held in ((first, second), (second, first)):
        terms = torch.cat((bank.training(held), extra), 2)
        head = FoldReadout.fit(terms[source], b[source], count, k)
        scores[held] = head.apply(terms[held])
    final = FoldReadout.fit(torch.cat((bank.training(order[:0]), extra), 2), b, count, k)
    return _KeyPrior(bank.index, geo.tree, final, scores, order, memory)


# ---- Models in the measured path
class ParallelReader(compact.CompactReader):
    """Fit a tree-free or concurrent U reader with an unchanged deep backbone.

    Parameters
    ----------
    model_path : str or Path
        Local frozen classifier.
    active_rows : int
        Number of real rows visible to all deep blocks.
    sample_seed : int
        Selection, address and calibration seed.
    kind : str
        sparse and isotropic index U, vector and uniform index K+U.
        Only overlap and fused use the parallel tree fit on K+U geometry.
        The trees and geometry parameters are trained on U alone.
    strength : str
        off, resolution, variance or input.
    device : str
        Device for all operations.
    use_amp : bool
        Keep the first column block protected when AMP is enabled.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        kind: str = "vector",
        strength: str = "resolution",
        device: str = "cuda:0",
        use_amp: bool = True,
    ):
        super().__init__(model_path, active_rows, sample_seed=sample_seed, kind=kind,
                         strength=strength, device=device, use_amp=use_amp)

    @torch.no_grad()
    def _fit_view(self, engine, precision: str, x, labels, plan: AnchorPlan | None = None) -> ParallelReader:
        if (self.strength not in compact.RULES.values() or self.kind not in KINDS
                or self.cache or len(labels) - self.active_rows < 256 or self.active_rows < 2):
            raise ValueError("Invalid parallel lookup")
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
        self.posterior_ = _fit(
            self.kind, self.support_[keep], self.labels_[keep], engine.n_classes_,
            self.sample_seed, self.support_[ids], self.labels_[ids], self.metric_steps,
        )
        return self


class FullParallel(ParallelReader, study._FullEvidence):
    """Use the same tree-free posterior on top of N active supports."""

    @torch.no_grad()
    def fit(self, X, y):
        """Fit the quarter partition, then restore the full neural sample."""
        if self.strength != "off" or self.kind not in FULL.values() or self.active_rows != len(y):
            raise ValueError("Expected a full comparator")
        return study._FullEvidence.fit(self, X, y)


def _estimator(args: argparse.Namespace, point: str, n: int, seed: int):
    key, percent = study._parse(point)
    if key in FULL:
        return FullParallel(study.scale.OFFICIAL, n, sample_seed=seed, kind=FULL[key], strength="off")
    if key not in POINTS:
        return reach._estimator(args, point, n, seed)
    kind, strength = POINTS[key]
    return ParallelReader(study.scale.OFFICIAL, math.ceil(n * percent / 100),
                          sample_seed=seed, kind=kind, strength=strength)
