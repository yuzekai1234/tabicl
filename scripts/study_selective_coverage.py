"""Vary the number of unselected feature-label pairs at fixed neural inputs.

    python scripts/study_selective_coverage.py --name a311_dev --devices 0 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_coverage.py --name a311_dev --summary coverage_311_dev --trace a220_trace

Record every subset hash and check the zero-write references. A measure of
information use with shared stages, not an independent timing comparison.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

import _selective_coverage as coverage
import _selective_omitted as omitted
import _selective_branch_pairs as branch
import _selective_sorted_memory as ordered
import _selective_moments as moments
import _selective_key_memory as memory
import _selective_signal as signal
from _selective_paired_run import launch
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("subset", "count")
CONTROL = ("input", "reassign", "support", "query", "wrong")
BASES = (*coverage.FRACTIONS, "null")
RULES = SHARED + tuple(r + p + m for r in coverage.READERS for p in BASES for m in ("", "late")) + tuple(
    r + op for r in coverage.READERS for op in CONTROL
)


# ---- The same K real feature rows with the same native label projection
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    q, a, b = x[n:], x[ids], y[ids]
    model, config = clf.model_.icl_predictor, clf.inference_config_
    if len(probes) or args.encoder != "first":
        raise ValueError("Require a single probe-free AMP context")
    target = torch.cat((a, q))
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student.row_memory = "none"
    student.feature_groups = "none"
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    keep = torch.ones(n, dtype=torch.bool, device=x.device)
    keep[ids] = False
    u = torch.nonzero(keep).flatten()
    mass = torch.bincount(y[u].long(), minlength=c)
    h = tiled_rows(clf.model_, target[None], b[None], config, args.encoder)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), b[None])

    def forward(delta: Tensor | None) -> tuple[Tensor, dict]:
        def predict() -> Tensor:
            support, query = active, h[:, k:]
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                if delta is not None:
                    support = (support.float() + delta[:, :k]).to(support.dtype)
                    query = (query.float() + delta[:, k:]).to(query.dtype)
                return read_context(model, support, query, c)[0].float() / clf.softmax_temperature

        return ledger.measure(predict)

    raw, cost = forward(None)
    baseline = raw + student.shift_
    yield "subset", raw, cost, {}
    yield "count", baseline, cost, {}
    held = {}
    for name, local, labels in coverage._sources(y[u], seed):
        rows = u[local]
        signals = coverage._read(x[rows], labels, mass, seed, a, b, q, student.metric_steps)
        note = dict(coverage_name=name, read_rows=len(rows), available=len(u), bank_sha=anchor._signature(rows),
                    label_sha=anchor._signature(labels.long()))
        for reader, msg in signals.items():
            shallow = msg.scores[k:]
            delta, _ = signal._write(h, msg, "resolution")
            logits, visits = forward(delta)
            shifted = logits + student.shift_
            yield reader + name, .75 * shifted + .25 * shallow, visits, note
            yield reader + name + "late", .75 * baseline + .25 * shallow, cost, note
            if name == "full":
                held[reader] = shallow
                yield reader + "input", shifted, visits, note
                for part in ("reassign", "support", "query"):
                    if part == "reassign":
                        change = coverage._reassign(delta, msg, seed)
                    else:
                        change = delta.clone()
                        if part == "support":
                            change[:, k:] = 0.
                        else:
                            change[:, :k] = 0.
                    alt, levels = forward(change)
                    yield reader + part, .75 * (alt + student.shift_) + .25 * shallow, levels, note
            elif name == "null":
                # Keep the true output posterior to isolate the corrupted input alone.
                yield reader + "wrong", .75 * shifted + .25 * held[reader], visits, note


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(
        *SHARED, "completefull", "completefulllate", "unionfull", "unionfulllate",
    ), files=(signal.__file__, memory.__file__, moments.__file__, ordered.__file__, branch.__file__,
              omitted.__file__, coverage.__file__))
