"""Check which U channels matter without iterative tree building or a learned distance.

    python scripts/study_selective_sorted_memory.py --name a271_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_sorted_memory.py --name a271_dev --summary sorted_271_dev --trace a220_trace

Identical K and identical encoder without extra columns. Read sorted windows,
add class moments, then add exact cells. The plain logit controls use the same
prior adjustment and no output blend. Do not time these shared activations.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
from tabicl._model._anchor_posterior import RowMessage
import _selective_bipartite as graph
import _selective_sorted_memory as ordered
import _selective_moments as moments
import _selective_key_memory as memory
import _selective_signal as signal
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("only", "baredual")
SOURCES = ("rank", "stats", "fast")
MODES = ("late", "resolution", "root", "input")
RULES = SHARED + ("bareresolution", "prioronly") + tuple(s + m for s in SOURCES for m in MODES)


# ---- Sorted memory with independent channel additions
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
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    message = student._message(target, k)
    keep = torch.ones(n, dtype=torch.bool, device=x.device)
    keep[ids] = False
    full = ordered.SortedMemory.fit(x[:n][keep], y[keep], c, seed)
    indices = (
        replace(full, evidence=None),
        replace(full, evidence=replace(full.evidence, exact=None)),
        full,
    )
    terms = full.read(target[:k])
    states = {}
    for key, index in zip(SOURCES, indices):
        prior = ordered.SortedPrior.fit(index, target[:k], labels[0], seed, terms=terms[:, :, :index.width].contiguous())
        if not torch.equal(prior.order, message.fold_order):
            raise ValueError("Fold rotations differ")
        states[key] = RowMessage(prior.read(target, k), k, .5, fold_order=prior.order)

    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    for name in RULES:
        key = next((s for s in SOURCES if name.startswith(s)), None)
        msg = message if key is None else states[key]
        diag = {}
        if name in ("prioronly", "only") or name.endswith("late"):
            delta = None
        elif name == "baredual":
            delta = msg(h)
        elif name.endswith("resolution"):
            delta, diag = signal._write(h, msg, "resolution")
        else:
            delta = graph._write(h, msg, "root")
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
        if name == "prioronly" or name.endswith("input"):
            adjusted = output + student.shift_
        else:
            adjusted = student._correct(query, output, msg.scores[k:])
        yield name, adjusted, cost, diag


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "prioronly", "fastlate", "bareresolution"),
           files=(signal.__file__, memory.__file__, moments.__file__, ordered.__file__, graph.__file__))
