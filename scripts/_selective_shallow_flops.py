"""Bounded, shape-only operation traces for the support reader.

Use via study_selective_flops.py. Record dense contractions separately
from solve estimates, scalar arithmetic and non-FLOP workload counters.
Do not use timing observations collected under this instrument.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from functools import wraps
import inspect
import math
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_distinct import DistinctIndex, LeafMemory, LEAF_BUDGETS
from tabicl._model._anchor_fold import FoldBank, FoldReadout
from tabicl._model._anchor_ivf import InvertedBank
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._anchor_posterior import Pullback
from tabicl._model._metric import MetricMemory


# ---- Scalar arithmetic is a separate, incomplete companion to MAC work
BASIC = {"add", "sub", "rsub", "mul", "div", "neg", "reciprocal"}
SPECIAL = {"log", "log1p", "exp", "expm1", "sqrt", "rsqrt", "tanh", "sigmoid", "asinh", "erf", "lgamma"}
MATRICES = {"mm", "bmm", "mv", "dot", "addmm", "baddbmm", "addmv"}
MIXED = {"addmm", "baddbmm", "addmv"}
STAGES = ("select", "prepare", "metric", "index", "tree", "support", "calibrate", "write",
          "query", "project", "output")


def _record(tag: str, args: tuple, kwargs: dict, out, work: Counter, trace: Counter, mult: int = 1) -> None:
    """Charge by actual tensor multiplicity without reading values or synchronizing."""
    a = args[0] if args and isinstance(args[0], Tensor) else None
    result = out if isinstance(out, Tensor) else None
    n = result.numel() if result is not None else 0
    if tag in MATRICES:
        i = int(tag in MIXED)
        left, right = args[i:i + 2]
        if left.is_floating_point():
            # Matrix input with shape (..., m, k) and a (..., k, n) or vector operand.
            work["matmul"] += mult * 2 * n * left.shape[-1]
            if i:
                work["scalar"] += mult * n * (
                    int(kwargs.get("beta", 1) != 0) + int(kwargs.get("alpha", 1) != 1)
                    + int(kwargs.get("beta", 1) not in (0, 1))
                )
            trace[(tag, tuple(left.shape), tuple(right.shape), tuple(result.shape))] += mult
        return
    if tag in ("_linalg_solve_ex", "linalg_solve_ex", "linalg_solve", "linalg_solve_triangular",
               "linalg_cholesky_ex", "linalg_cholesky"):
        p = a.size(-1)
        batch = math.prod(a.shape[:-2])
        if "cholesky" in tag:
            approx = p ** 3 / 3
            nrhs = 0
        else:
            rhs = args[1]
            nrhs = rhs.numel() // (p * batch)
            if "triangular" in tag:
                approx = p * p * nrhs
            else:
                approx = 2 * (p ** 3) / 3 + 2 * p * p * nrhs
        work["solve"] += round(batch * approx) * mult
        trace[(tag, tuple(a.shape), (nrhs,), ())] += mult
        return
    if tag.startswith(("linalg_", "_linalg_")) and "vector_norm" not in tag and "check_errors" not in tag:
        work["other_linalg_calls"] += mult
        trace[(tag, tuple(a.shape) if a is not None else (), (), ())] += mult
    kind = tag.removesuffix("_")
    if a is not None:
        if kind in ("sort", "argsort"):
            work["sort_items"] += mult * a.numel()
        elif kind == "topk":
            work["topk_items"] += mult * a.numel()
        elif kind in ("_unique2", "unique_dim", "unique_consecutive"):
            work["unique_items"] += mult * a.numel()
        elif kind in ("searchsorted", "bucketize"):
            work["search_keys"] += mult * n
        elif kind in ("_softmax", "_log_softmax"):
            work["softmax_items"] += mult * n
        elif kind in ("scatter_add", "index_add"):
            src = args[3]
            work["scatter_items"] += mult * src.numel()
            if src.is_floating_point():
                work["scalar"] += mult * src.numel()
        elif kind in ("gather", "index_select", "index", "take_along_dim"):
            work["gather_items"] += mult * n
    if not n or not result.is_floating_point():
        return
    if kind in BASIC:
        extra = int(kind in ("add", "sub") and kwargs.get("alpha", 1) != 1)
        work["scalar"] += mult * n * (1 + extra)
    elif kind in ("addcmul", "addcdiv", "lerp"):
        work["scalar"] += mult * n * (3 if kind == "lerp" or kwargs.get("value", 1) != 1 else 2)
    elif kind == "pow" and len(args) == 2 and isinstance(args[1], (float, int)) and args[1] == 2:
        work["scalar"] += mult * n
    elif kind in ("sum", "mean") and a is not None:
        work["scalar"] += mult * max(0, a.numel() - n * int(kind == "sum"))
    elif kind == "cumsum" and a is not None and a.shape[args[1]]:
        work["scalar"] += mult * (n - n // a.shape[args[1]])
    elif kind in SPECIAL or kind == "pow":
        work["special_items"] += mult * n


class _Trace(TorchDispatchMode):
    def __init__(self, meter: ReaderMeter):
        super().__init__()
        self.meter = meter

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        m = self.meter
        if m.stage:
            mult = 1
            if m.captured and torch.cuda.is_current_stream_capturing():
                mult = m.captured
            tag = func._schema.name.split("::")[-1]
            _record(tag, args, kwargs, out, m.data[m.stage], m.histogram[m.stage], mult)
        return out


# ---- Separate support and query work. Count search padding and CUDA graph replays.
class ReaderMeter:
    """Per-call, shape-only counters for one support and query pair.

    Use hooks() once around an experiment. Activate a named scope only
    around reader work. Do not run different estimators concurrently.
    """

    def __init__(self):
        self.data = defaultdict(Counter)
        self.histogram = defaultdict(Counter)
        self.stage = ""
        self.captured = 0
        self.query_projection = None

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Nest smaller activities under a global read, fit or prediction."""
        if name not in STAGES:
            raise ValueError("Unknown stage")
        old = self.stage
        self.stage = name
        try:
            if old:
                yield
            else:
                with _Trace(self):
                    yield
        finally:
            self.stage = old

    def _ivf(self, obj: InvertedBank, z: Tensor, paths: int, tile: int) -> None:
        g, w, d = obj.keys.shape
        n = len(z)
        visits = n * paths
        packed = math.ceil((visits + (g - 1) * (tile - 1)) / tile) * tile
        dst = self.data[self.stage]
        dst["ivf_rows"] += n
        dst["centroid_scores"] += n * g
        dst["list_slots"] += visits * w
        dst["packed_slots"] += packed * w
        dst["pad_flops"] += (packed - visits) * w * d * 2
        # Lists differ by at most one key. With no readback of the selected
        # list ids this is the maximum possible waste on their short tails.
        dst["tail_bound"] += 2 * n * min(paths, g * w - obj.size) * d
        dst["search_mm"] += 2 * (g * n + packed * w) * d

    @contextmanager
    def hooks(self) -> Iterator[ReaderMeter]:
        """Charge each dispatch to its most specific stage, never twice."""
        with ExitStack() as stack:
            def wrap(owner: type, method: str, name: str) -> None:
                attr = inspect.getattr_static(owner, method)
                bound = isinstance(attr, classmethod)
                original = attr.__func__ if bound else attr

                @wraps(original)
                def call(obj, *args, **kwargs):
                    stage = name or self.stage
                    if owner is Pullback and method == "message":
                        stage = "project" if obj is self.query_projection else "write"
                    if not stage:
                        return original(obj, *args, **kwargs)
                    with self.phase(stage):
                        count = self.data[stage]
                        previous = self.captured
                        if owner is InvertedBank:
                            self._ivf(obj, args[0], args[1], args[3])
                        if owner is LeafMemory:
                            source, budget = args[0], args[2]
                            steps, depth, bins, cap, _ = LEAF_BUDGETS[budget]
                            rows, cols = len(source.visible), source.x.size(1)
                            candidates = min(cols, 16)
                            count["trees"] += steps[-1]
                            count["tree_routes"] += steps[-1] * depth * rows
                            count["hist_visits"] += steps[-1] * depth * candidates * min(cap, rows)
                            count["thresholds"] += steps[-1] * ((1 << depth) - 1) * candidates * (bins - 1)
                            # One eager tree. Capturing records but does not run a step.
                            # Each subsequent tree replays these captured operators.
                            self.captured = steps[-1] - 1 if source.x.is_cuda else 0
                        if owner is ResidualTables:
                            trees, leaves = obj.tables.shape[:2]
                            count["tree_routes"] += trees * (leaves.bit_length() - 1) * len(args[0])
                        try:
                            result = original(obj, *args, **kwargs)
                        finally:
                            self.captured = previous
                        if owner is Pullback and method == "fit":
                            if self.query_projection is None:
                                self.query_projection = result
                        return result

                stack.enter_context(patch.object(owner, method, classmethod(call) if bound else call))

            for cls, method, tag in (
                (SupportMap, "fit", "metric"), (MetricMemory, "fit", "metric"),
                (DistinctIndex, "build", "index"), (LeafMemory, "fit", "tree"),
                (FoldBank, "build", "support"), (FoldBank, "training", "support"),
                (FoldReadout, "fit", "calibrate"), (FoldReadout, "apply", ""),
                (InvertedBank, "_lookup", ""), (ResidualTables, "retrieve", ""),
                (Pullback, "fit", "write"), (Pullback, "message", "write"),
            ):
                wrap(cls, method, tag)
            yield self

    def report(self) -> dict:
        """Provide self-contained aggregate and per-stage results."""
        sums = Counter()
        for key in self.data:
            sums.update(self.data[key])
        if sums["search_mm"] > sums["matmul"] or sums["pad_flops"] + sums["tail_bound"] > sums["search_mm"]:
            raise ValueError("Invalid search accounting")
        return {"stages": {s: dict(row) for s, row in self.data.items()}, "total": dict(sums),
                "shapes": {s: [[tag, left, right, out, copies] for (tag, left, right, out), copies in row.items()]
                           for s, row in self.histogram.items()}}
