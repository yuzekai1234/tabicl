"""Test adaptive U pseudocounts and interactions under fixed K and 21 slots.

    python scripts/study_selective_adaptive_keys.py --name a300_dev --devices 2 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_adaptive_keys.py --name a300_keys --devices 2 --execute
    python scripts/study_selective_adaptive_keys.py --name a300_keys --summary adaptive_300 --trace a244_trace

All strategies use the original unaugmented column encoder. Every added term
is fitted on U. This shared-work comparison cannot establish latency.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._anchor_fold import FoldGeometry, FoldBank, FoldReadout
import _selective_adaptive_keys as adaptive
import _selective_key_memory as memory
import _selective_signal as signal
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("only", "baredual")
SOURCES = ("pair", *adaptive.KINDS)
MODES = ("late", "resolution", "variance", "input")
RULES = SHARED + ("bareresolution", "barevariance") + tuple(s + m for s in SOURCES for m in MODES)


# ---- One common trajectory of masked votes, with four alternative low-width extensions
@torch.no_grad()
def _scores(
    x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor, q: Tensor, steps: int,
) -> dict[str, RowMessage]:
    k = len(a)
    geo = FoldGeometry.fit(x, y, c, seed, "wide", steps, False)
    bank = FoldBank.build(geo, a, b)
    rng = torch.Generator(device=y.device).manual_seed(seed + 143)
    order = torch.randperm(k, device=y.device, generator=rng)
    first, second = order.tensor_split(2)
    folds = [(first, second), (second, first), (order.new_empty(0), order.new_empty(0))]
    basic = [bank.training(held) for _, held in folds]
    lookup = bank.predict(q)
    total = torch.bincount(y.long(), minlength=c)
    states = {}
    for source in ("base", *SOURCES):
        if source == "base":
            auxiliary = a.new_empty(k + len(q), c, 0, dtype=torch.float32)
        else:
            if source == "pair":
                index = memory.KeyMemory.fit(x, y, c)
            else:
                index = adaptive.AdaptiveKeys.fit(x, y, c, source)
            auxiliary = index.read(torch.cat((a, q)))
            del index
        values = a.new_empty(k + len(q), c, dtype=torch.float32)
        for level, (seen, held) in enumerate(folds):
            terms = torch.cat((basic[level], auxiliary[:k]), 2) if auxiliary.size(2) else basic[level]
            if len(held):
                readout = FoldReadout.fit(terms[seen], b[seen], total, k)
                values[held] = readout.apply(terms[held])
            else:
                readout = FoldReadout.fit(terms, b, total, k)
                qry = torch.cat((lookup, auxiliary[k:]), 2) if auxiliary.size(2) else lookup
                values[k:] = readout.apply(qry)
        states[source] = RowMessage(values, k, .5, fold_order=order)
    return states


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    query = x[n:]
    target = torch.cat((x[ids], query))
    model, config = clf.model_.icl_predictor, clf.inference_config_
    if len(probes) or args.encoder != "first":
        raise ValueError("Use the production AMP policy with zero probe slots")

    labels = y[ids][None]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student.row_memory, student.feature_groups = "none", "none"
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    keep = torch.ones(n, dtype=torch.bool, device=x.device)
    keep[ids] = False
    states = _scores(x[:n][keep], y[keep], c, seed, x[ids], y[ids], query, student.metric_steps)
    message = states["base"]

    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    for name in RULES:
        key = next((s for s in SOURCES if name.startswith(s)), None)
        msg = message if key is None else states[key]
        diag = {}
        if name == "only" or name.endswith("late"):
            delta = None
        elif name == "baredual":
            delta = msg(h)
        elif name.endswith(("resolution", "input")):
            delta, diag = signal._write(h, msg, "resolution")
        elif name.endswith("variance"):
            delta, diag = signal._write(h, msg, "variance")
        else:
            delta = msg(h)
        if delta is not None:
            diag.update(signal._relative(h, delta, k))

        def forward() -> Tensor:
            a, q = active, h[:, k:]
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                if delta is not None:
                    a = (a.float() + delta[:, :k]).to(a.dtype)
                    q = (q.float() + delta[:, k:]).to(q.dtype)
                return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

        output, cost = ledger.measure(forward)
        if name.endswith("input"):
            adjusted = output + student.shift_
        else:
            adjusted = .75 * (output + student.shift_) + .25 * msg.scores[k:]
        yield name, adjusted, cost, diag


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED,
           refs=(*SHARED, "bareresolution", "barevariance", "pairresolution", "pairvariance", "pairlate"),
           files=(signal.__file__, memory.__file__, adaptive.__file__))
