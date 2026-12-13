"""Stress-test evidence sources, prevalence and independent nested-fold gates.

    python scripts/study_selective_reliability.py --name audit --collection followup --devices 2 \
        --profiles 4 --seeds 17 --kinds base union --rules resolution guard trust vote joint --execute
    python scripts/report_selective_flops.py --name audit --summary inspect_audit

The ordinary late control always uses beta=.25. vote and stop add only an
audited late channel, with different beta. Each joint arm has a matched
input-only variant. Their difference isolates the output dose at that write.
The full comparator uses the common unmodified beta=.25. Statistical
diagnostics are measured offline and do not contribute to predictions.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor

import _selective_flop_context as work
import _selective_reliable as reliable
import _selective_sources as sources
import _selective_transfer_gate as proxy
from _selective_experiment import launch
from _selective_shallow_flops import ReaderMeter


# ---- Independent nested reliability and one deep context per reported predictor
RULES = ("resolution", "variance", *reliable.POLICIES)
BASES = ("resolution", "variance")


def _shrink(
    delta: Tensor, order: Tensor, policy: str, audit: reliable.Credit,
) -> tuple[Tensor, Tensor, dict, dict]:
    meter = ReaderMeter()
    k = len(order)
    with meter.phase("write"):
        factors, output = audit.weights(policy)
        gain = delta.new_empty(k)
        for i, rows in enumerate(order.tensor_split(2)):
            gain[rows] = factors[i]
        adjusted = delta.new_empty(delta.shape)
        adjusted[:, :k] = delta[:, :k] * gain[None, :, None]
        beta = .25 * output
    with meter.phase("project"):
        adjusted[:, k:] = delta[:, k:] * factors[2]
    info = dict(gate_left=float(factors[0]), gate_right=float(factors[1]),
                gate_new=float(factors[2]), beta=float(beta))
    return adjusted, beta, info, meter.report()


def _active(
    table: work.Table,
    ctx: work.Context,
    raw: work.NativeResult,
    teacher: work.NativeResult,
    shared: tuple,
    ids: Tensor,
    shift: Tensor,
    seed: int,
    kind: str,
    rules: list[str],
) -> Iterator[dict]:
    selection, prevalence = shared
    k = len(ids)
    src, scores, reader = sources.prepare(table, ids, seed, kind)
    order, evidence = src.order, scores[k:]
    detail = reliable._diagnostics(scores[:k], src.local.y, src.u_count)
    charges = (selection, prevalence, reader)
    late, end = work._final(raw.logits, shift, evidence)
    yield dict(**work._record(table, kind + "_late", raw, late, *charges, end), **detail, beta=.25, gate_new=0.)
    dense, end = work._final(teacher.logits, None, evidence)
    yield dict(**work._record(table, kind + "_full", teacher, dense, selection, reader, end), **detail, beta=.25)
    if any(rule not in BASES for rule in rules):
        credit, audit = src.audit(ctx.hidden[0, :k])
        stats = credit.details()
    common = None
    for rule in rules:
        tag = kind + "_" + rule
        if rule in BASES:
            if rule == "resolution":
                common = work._write(ctx, scores, order, rule)
                delta, write = common
            else:
                delta, write = work._write(ctx, scores, order, rule)
            beta, info = .25, dict(gate_new=1., beta=.25)
            live = ctx.evaluate(delta)
            extra = (write,)
        elif rule in ("vote", "stop"):
            # Explicit output-only arm: no fictitious neural prefix, no pullback.
            meter = ReaderMeter()
            with meter.phase("write"):
                beta = .25 * credit.weights(rule)[1]
            live = raw
            info = dict(gate_new=0., gate_left=0., gate_right=0., beta=float(beta), **stats)
            extra = (audit, meter.report())
        else:
            if common is None:
                common = work._write(ctx, scores, order, "resolution")
            delta, beta, info, modifier = _shrink(common[0], order, rule, credit)
            info.update(stats)
            live = ctx.evaluate(delta)
            extra = (common[1], audit, modifier)
        # Shift always uses all support counts. At zero dose this reference is
        # the corresponding count-only estimator with exactly the same K.
        input_only, end = work._final(live.logits, shift, None)
        # For vote/stop, the input null runs the same reader and gate with
        # beta forced to zero. The cheaper equivalent is separately reported as count.
        input_bill = (*charges, *extra)
        yield dict(**work._record(table, tag + "_input", live, input_only, *input_bill, end),
                   **detail, **dict(info, beta=0.))
        meter = ReaderMeter()
        with meter.phase("output"):
            fused = (1. - beta) * input_only + beta * evidence
        yield dict(**work._record(table, tag, live, fused, *charges, *extra, end, meter.report()),
                   **detail, **info)


@torch.no_grad()
def _draw(
    table: work.Table,
    teacher: work.NativeResult,
    k: int,
    seed: int,
    kinds: list[str],
    rules: list[str],
) -> Iterator[dict]:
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
        yield from _active(table, ctx, raw, teacher, (selection, prior), ids, shift, seed, kind, rules)


@contextmanager
def _session() -> Iterator[None]:
    with patch.object(work, "draw", _draw):
        yield


if __name__ == "__main__":
    launch(__file__, __doc__, kinds=sources.KINDS, writes=RULES, modules=(reliable, sources, proxy), session=_session)
