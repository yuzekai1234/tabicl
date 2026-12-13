"""One measured forward per distinct prediction path, no timing loop.

Use via study_selective_flops.py. Avoid rerunning a shared neural prefix
while charging its full cost to every arm that requires it. Never merge two
sets of predictions except for the explicit fixed-weight output operation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

import _selective_augmented_reader as relations
import _selective_calibrated as readers
import _selective_compact_reader as compact
import _selective_delivery as study
from _selective_neural_flops import NeuralSpec, ShapeTrace
from _selective_shallow_flops import ReaderMeter
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_selection import select_anchors
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Native encoder and deep token ledger. The last CLS-only attention is charged as executed.
def _hash(ids: Tensor) -> str:
    return hashlib.sha256(np.asarray(ids.cpu(), dtype="<i8").tobytes()).hexdigest()


@dataclass
class NativeResult:
    """One charged neural pass before prevalence adjustment or outside votes."""

    logits: Tensor
    k: int
    key: str
    cost: dict
    shapes: list
    ledger: dict


class Context:
    """One set of ordered real rows with an uncached query block."""

    def __init__(self, table: Table, ids: Tensor):
        self.table = table
        self.k = len(ids)
        self.key = _hash(ids)
        self.target = torch.cat((table.x[ids], table.query))
        self.labels = table.y[ids][None]
        self.cost = table.spec.count(self.k, len(table.query), table.x.size(1))
        model, config = table.model, table.config
        with ShapeTrace(model).capture() as prefix:
            self.hidden = tiled_rows(model, self.target[None], self.labels, config, "first")
            with torch.autocast(table.x.device.type, enabled=config.ICL_CONFIG.use_amp):
                self.active = model.icl_predictor.prepare_repr_cache(self.hidden[:, :self.k].clone(), self.labels)
        self.linear, self.shapes = prefix.actual, prefix.shapes

    @torch.no_grad()
    def evaluate(self, delta: Tensor | None = None) -> NativeResult:
        """Execute exactly one ICL pass and independently verify the prefix plus suffix."""
        info, k = self.table, self.k
        predictor = info.model.icl_predictor

        def forward() -> Tensor:
            a, z = self.active, self.hidden[:, k:]
            with torch.autocast(info.x.device.type, enabled=info.config.ICL_CONFIG.use_amp):
                if delta is not None:
                    a = (a.float() + delta[:, :k]).to(a.dtype)
                    z = (z.float() + delta[:, k:]).to(z.dtype)
                return read_context(predictor, a, z, info.c)[0].float() / info.clf.softmax_temperature

        with ShapeTrace(info.model).capture() as trace:
            values, ledger = study.DeepLedger(predictor).measure(forward)
        study._verify_trace(ledger, k, len(info.query))
        trace.actual.update(self.linear)
        trace.shapes.update(self.shapes)
        trace.verify(self.cost)
        shapes = [[*s, v] for s, v in trace.shapes.items()]
        return NativeResult(values, k, self.key, self.cost, shapes, ledger)


class Table:
    """Consistent official weights, precision, columns, row order and class mapping."""

    def __init__(self, batch: tuple):
        split, x, y, q, target, *_ = batch
        base = AnchorClassifier.from_budget(study.scale.OFFICIAL, len(y), sample_seed=17, device="cuda:0")
        base.fit(x, y)
        self.x, self.y, self.query = base.support_, base.labels_, base._query(q)
        self.clf = base.engine_
        self.c = self.clf.n_classes_
        self.model, self.config = self.clf.model_, self.clf.inference_config_
        self.spec = NeuralSpec.read(self.model)
        self.truth = target
        self.labels = np.unique(np.concatenate([y, target]))
        self.order = next(iter(self.clf.ensemble_generator_.class_shuffles_.values()))[0]
        if (base.precision_ != "first" or base.preprocessing != "codes" or self.c != len(self.labels)
                or len(self.spec.icl) != 12 or base.n_contexts_ != 1 or base.posterior_ is not None):
            raise ValueError("Not a single native support-only preprocessing view")

    def metrics(self, logits: Tensor) -> dict:
        """Pass query outcomes only to the external scorer."""
        probabilities = logits.softmax(1).cpu().numpy()[:, self.order]
        if not np.isfinite(probabilities).all():
            raise ValueError("Nonfinite probability")
        return study.bench.metrics(self.truth, self.clf.classes_, probabilities, self.labels)


# ---- Each named contrast gets its own operation bill
def _combine(*reports: dict) -> dict:
    stages, shapes, counts = {}, {}, Counter()
    for row in reports:
        for name, data in row["stages"].items():
            stages.setdefault(name, Counter()).update(data)
            counts.update(data)
        for name, events in row["shapes"].items():
            shapes.setdefault(name, []).extend(events)
    return dict(stages=stages, total=counts, shapes=shapes)


def _select(table: Table, k: int, seed: int, pure: bool) -> tuple[Tensor, dict]:
    meter = ReaderMeter()
    with meter.phase("select"):
        if pure:
            ids = select_anchors(table.x, table.y, table.c, k, seed, "sample")
        else:
            ids = AnchorPlan.build(table.x, table.y, table.c, k, seed, 4096, "sample", 2048).ids
    if len(ids) != k or ids.unique().numel() != k:
        raise ValueError("Support budget or uniqueness failed")
    return ids, meter.report()


def _prevalence(table: Table, ids: Tensor) -> tuple[Tensor, dict]:
    meter = ReaderMeter()
    with meter.phase("prepare"):
        def prior(y: Tensor) -> Tensor:
            return (torch.bincount(y.long(), minlength=table.c) + 1.).log()
        gap = prior(table.y) - prior(table.y[ids])
        shift = gap - gap.mean()
    return shift, meter.report()


def _prior(
    table: Table, ids: Tensor, seed: int, kind: str,
) -> tuple[Tensor, Tensor, dict]:
    """Fit once, score each new row independently and keep both calibration folds blind."""
    meter = ReaderMeter()
    x, y, c, k = table.x, table.y, table.c, len(ids)
    with meter.hooks():
        with meter.phase("prepare"):
            keep = torch.ones(len(y), dtype=torch.bool, device=x.device)
            keep[ids] = False
            args = x[keep], y[keep], c, seed, x[ids], y[ids], 16
            if kind == "base":
                bank = readers.FoldPrior.fit(*args[:4], "wide", args[-1], args[4:6])
            elif kind in ("pair", "union"):
                bank = readers._KeyPrior.compile(*args, moments=kind == "union")
            elif kind in relations.KINDS:
                bank = relations._posterior(kind, *args)
            else:
                raise ValueError("Unknown reader")
        with meter.phase("query"):
            scores = torch.cat((bank.active, bank.read(table.query)))
    if scores.shape != (k + len(table.query), c):
        raise ValueError("Missing query or support evidence")
    return scores, bank.order, meter.report()


def _write(
    ctx: Context, scores: Tensor, order: Tensor, rule: str,
) -> tuple[Tensor, dict]:
    meter = ReaderMeter()
    with meter.hooks(), meter.phase("write"):
        cls = {"resolution": readers._Resolved, "variance": compact._Variance}[rule]
        delta = cls(scores, ctx.k, .5, None, order)(ctx.hidden)
        # The addition at the two entry points is executed by Context.evaluate.
        meter.data["write"]["scalar"] += delta[:, :ctx.k].numel()
        meter.data["project"]["scalar"] += delta[:, ctx.k:].numel()
    return delta, meter.report()


def _final(
    logits: Tensor, shift: Tensor | None, shallow: Tensor | None,
) -> tuple[Tensor, dict]:
    meter = ReaderMeter()
    with meter.phase("output"):
        if shift is not None:
            logits = logits + shift
        if shallow is not None:
            logits = .75 * logits + .25 * shallow
    return logits, meter.report()


def _record(
    table: Table, name: str, result: NativeResult, logits: Tensor, *bills: dict,
) -> dict:
    return dict(arm=name, slots=result.k, assigned=result.key, neural=result.cost, trace=result.ledger,
                neural_shapes=result.shapes, reader=_combine(*bills), **table.metrics(logits))


@torch.no_grad()
def full(table: Table) -> tuple[NativeResult, dict]:
    """Charge a single reference on the full table. All other arms use the identical input view."""
    result = Context(table, torch.arange(len(table.y), device=table.y.device)).evaluate()
    return result, _record(table, "full", result, result.logits)


@torch.no_grad()
def draw(
    table: Table, teacher: NativeResult, k: int, seed: int, kinds: list[str], rules: list[str],
) -> Iterator[dict]:
    """Deliver matched selection, output-only, input-only, joint and full-evidence arms."""
    pure, basic = _select(table, k, seed, True)
    sample = Context(table, pure).evaluate()
    yield _record(table, "stratified", sample, sample.logits, basic)
    ids, selection = _select(table, k, seed, False)
    ctx = Context(table, ids)
    raw = ctx.evaluate()
    yield _record(table, "subset", raw, raw.logits, selection)
    shift, prior = _prevalence(table, ids)
    count, end = _final(raw.logits, shift, None)
    yield _record(table, "count", raw, count, selection, prior, end)
    for kind in kinds:
        scores, order, reader = _prior(table, ids, seed, kind)
        evidence = scores[k:]
        late, end = _final(raw.logits, shift, evidence)
        yield _record(table, kind + "_late", raw, late, selection, prior, reader, end)
        restored, end = _final(teacher.logits, None, evidence)
        yield _record(table, kind + "_full", teacher, restored, selection, reader, end)
        for rule in rules:
            delta, write = _write(ctx, scores, order, rule)
            live = ctx.evaluate(delta)
            input_only, end = _final(live.logits, shift, None)
            yield _record(table, kind + "_" + rule + "_input", live, input_only,
                          selection, prior, reader, write, end)
            fused, end = _final(live.logits, shift, evidence)
            yield _record(table, kind + "_" + rule, live, fused, selection, prior, reader, write, end)
            del delta, live
