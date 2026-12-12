"""Overlap independent shallow tree and retrieval fits in one benchmark worker.

Used only by study_selective_backend.py --paired. These local patches leave
the production predictor and existing benchmark workers unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor

from tabicl._model import _anchor_distinct as distinct
from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_fold import FoldBank, FoldGeometry


# ---- The tree fit depends on the omitted features and labels alone
def _fit_tree(x: Tensor, y: Tensor, c: int, seed: int, budget: str, fused: bool) -> distinct.LeafMemory:
    stages, depth, bins, cap, eta = distinct.LEAF_BUDGETS[budget]
    fit = distinct.fit_graph if x.is_cuda else ResidualTables.fit
    options = {"fused_histogram": True} if fused else {}
    model = fit(x, y, c, seed, stages, depth, bins, 16, cap, 3., eta, stable=True, **options)
    return distinct.LeafMemory(model, None)


@contextmanager
def overlap_tree(schedule: str) -> Iterator[None]:
    """Compare reordered serial work, early join and late join against the original order."""
    if schedule == "reference":
        yield
        return
    if schedule not in ("serial", "metric", "index"):
        raise ValueError("Unknown schedule")
    original, populate = FoldGeometry.fit, FoldBank.build
    pending = {}

    def join(geometry: FoldGeometry) -> None:
        stream, tree = pending.pop(id(geometry))
        if stream is not None:
            reader = torch.cuda.current_stream(geometry.calibration.x.device)
            reader.wait_stream(stream)
            for tensor in tree.tensors():
                tensor.record_stream(reader)
        geometry.tree = tree

    def geometry_fit(
        x: Tensor, y: Tensor, c: int, seed: int, budget: str, steps: int, fused: bool,
    ) -> FoldGeometry:
        if budget == "none":
            raise ValueError("A tree is required for the execution schedule study")
        stream = None
        if schedule != "serial" and x.is_cuda:
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            # Callers own both tensors. Protect them even if fitting raises.
            x.record_stream(stream)
            y.record_stream(stream)
            with torch.cuda.stream(stream):
                tree = _fit_tree(x, y, c, seed, budget, fused)
        else:
            tree = _fit_tree(x, y, c, seed, budget, fused)
        # Original uses the same U and seed. Skip only its internal tree.
        geometry = original(x, y, c, seed, "none", steps, False)
        pending[id(geometry)] = (stream, tree)
        if schedule != "index":
            join(geometry)
        return geometry

    def bank_build(geometry: FoldGeometry, x: Tensor, y: Tensor, limit: int = 96) -> FoldBank:
        bank = populate(geometry, x, y, limit)
        if id(geometry) in pending:
            # Until the first tree read, the path needs only keys and distances.
            join(geometry)
            bank.tree = bank._tree(geometry, x)
        return bank

    with patch.object(FoldGeometry, "fit", staticmethod(geometry_fit)), patch.object(
        FoldBank, "build", staticmethod(bank_build),
    ):
        yield
        if pending:
            raise RuntimeError("A scheduled tree was never consumed")
