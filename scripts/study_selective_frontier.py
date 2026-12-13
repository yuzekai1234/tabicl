"""Output curves and a stronger full-context control for one real K.

    python scripts/study_selective_frontier.py --name frontier --collection uci --devices 4 \
        --profiles 4 --names Connect4 --seeds 17 --kinds fourth --rules resolution --execute
    python scripts/report_selective_flops.py --name frontier --summary frontier_scores

Important: in THIS study <reader>_full means N with the same K and Q
receiving the learned update. The additional U supports are untouched.
The N no-write output curve is recorded with prefix original_ in its row.
Curves are post-hoc diagnostics of a single prediction, not prediction
ensembles, selection policies or timing measurements. Never pool these
full controls with the earlier N output-only reference under the same name.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor

import _selective_flop_context as work
import _selective_sources as sources
import study_selective_polynomial as poly
import study_selective_screen as screening
from _selective_experiment import launch
from _selective_shallow_flops import ReaderMeter


# ---- A bounded set of uniform blending coefficients for each logit pair
GRID = (0, 10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100)
OPTIONS = tuple(dict.fromkeys((*poly.KINDS, *screening.screening.OPTIONS)))


@torch.no_grad()
def _curve(table: work.Table, deep: Tensor, shallow: Tensor) -> dict:
    result = {}
    if deep.shape != shallow.shape:
        raise ValueError("The curve requires exactly the same queries and classes")
    p, q = deep.softmax(1), shallow.softmax(1)
    for percent in GRID:
        beta = percent / 100.
        combined = (1. - beta) * deep + beta * shallow
        probability = ((1. - beta) * p + beta * q).clamp_min(1.e-30).log()
        for kind, estimate in (("logit", combined), ("prob", probability)):
            values = table.metrics(estimate)
            for metric in ("auc", "logloss", "acc"):
                result[f"{kind}_{percent}_{metric}"] = values[metric]
    return result


def _restore(delta: Tensor, ids: Tensor, n: int) -> tuple[Tensor, dict]:
    """Scatter only onto K and Q. There is no U self-label in this write."""
    meter = ReaderMeter()
    k = len(ids)
    with meter.phase("write"):
        if delta.ndim != 3 or delta.size(0) != 1 or not k < n or delta.size(1) <= k:
            raise ValueError("Wrong support or query layout")
        out = delta.new_zeros(1, n + delta.size(1) - k, delta.size(-1))
        out[:, ids] = delta[:, :k]
        # K and Q additions are already charged by the original message.
        meter.data["write"]["scalar"] += (n - k) * delta.size(-1)
    with meter.phase("project"):
        out[:, n:] = delta[:, k:]
    return out, meter.report()


@torch.no_grad()
def _full(table: work.Table) -> tuple[work.NativeResult, dict]:
    table.complete = work.Context(table, torch.arange(len(table.y), device=table.y.device))
    full = table.complete.evaluate()
    return full, work._record(table, "full", full, full.logits)


# ---- Independently execute the amended full path before any curve evaluation
def _joint(
    table: work.Table,
    teacher: work.NativeResult,
    ids: Tensor,
    ctx: work.Context,
    raw: work.NativeResult,
    selected: dict,
    shift: Tensor,
    prior: dict,
    seed: int,
    kind: str,
) -> Iterator[dict]:
    cls = screening.screening.Screen if kind in screening.screening.OPTIONS else poly.Expansion
    with patch.object(sources, "Source", cls):
        src, scores, reader = sources.prepare(table, ids, seed, kind)
    k, n = len(ids), len(table.y)
    evidence = scores[k:]
    delta, write = work._write(ctx, scores, src.order, "resolution")
    compact = ctx.evaluate(delta)
    expanded, scatter = _restore(delta, ids, n)
    restored = table.complete.evaluate(expanded)
    if restored.ledger != teacher.ledger or restored.key != teacher.key or restored.cost != teacher.cost:
        raise ValueError("Restoring U changed the neural budget")
    if compact.key != raw.key or compact.ledger != raw.ledger:
        raise ValueError("Changing representation changed the support mask")
    common = (selected, prior, reader)
    late, end = work._final(raw.logits, shift, evidence)
    yield dict(**work._record(table, kind + "_late", raw, late, *common, end),
               **_curve(table, raw.logits + shift, evidence))
    both, end = work._final(restored.logits, None, evidence)
    plain = {"original_" + k: v for k, v in _curve(table, teacher.logits, evidence).items()}
    yield dict(**work._record(table, kind + "_full", restored, both, selected, reader, write, scatter, end),
               **_curve(table, restored.logits, evidence), **plain, full_written=1)
    first, end = work._final(compact.logits, shift, None)
    yield work._record(table, kind + "_resolution_input", compact, first, *common, write, end)
    value, end = work._final(compact.logits, shift, evidence)
    yield dict(**work._record(table, kind + "_resolution", compact, value, *common, write, end),
               **_curve(table, first, evidence), **src.counts())


@torch.no_grad()
def _draw(
    table: work.Table, teacher: work.NativeResult, k: int, seed: int, kinds: list[str], rules: list[str],
) -> Iterator[dict]:
    if rules != ["resolution"]:
        raise ValueError("One matched write per prediction")
    pure, basic = work._select(table, k, seed, True)
    sample = work.Context(table, pure).evaluate()
    yield work._record(table, "stratified", sample, sample.logits, basic)
    ids, selection = work._select(table, k, seed, False)
    ctx = work.Context(table, ids)
    raw = ctx.evaluate()
    yield work._record(table, "subset", raw, raw.logits, selection)
    shift, prior = work._prevalence(table, ids)
    count, end = work._final(raw.logits, shift, None)
    yield work._record(table, "count", raw, count, selection, prior, end)
    for kind in kinds:
        yield from _joint(table, teacher, ids, ctx, raw, selection, shift, prior, seed, kind)


@contextmanager
def _session() -> Iterator[None]:
    with patch.object(work, "full", _full), patch.object(work, "draw", _draw):
        yield


if __name__ == "__main__":
    launch(__file__, __doc__, kinds=OPTIONS, writes=("resolution",),
           modules=(*screening.MODULES, screening), session=_session)
