"""Ablate sparse U retrieval with ranked coordinates and fixed K.

    python scripts/study_selective_curve.py --name a296_dev --devices 2 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_curve.py --name a296_dev --summary curve_296_dev --trace a220_trace

The null control reassigns U neighbor votes to other unique feature keys
after the geometry is fitted. All other channels and the K folds remain fixed.
This paired experiment shares work across arms and cannot measure speed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
from tabicl._model._anchor_posterior import RowMessage
import _selective_curve as curve
import _selective_branch_pairs as branch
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
SOURCES = ("routed", "combo", "null", "composite", "tree", "ordered")
MODES = ("late", "resolution", "variance", "input")
RULES = SHARED + ("bareresolution", "barevariance", "prioronly") + tuple(s + m for s in SOURCES for m in MODES)


# ---- Overlapping histograms and tree output affect the same K inputs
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
    paths = branch.PathMemory.fit(full, x[:n][keep], y[keep], seed)
    tree = replace(paths, separate=None, pairs=())
    index = curve.CurveIndex.fit(x[:n][keep], y[keep], c, full.axes, seed)
    rng = torch.Generator(device=y.device).manual_seed(seed + 344)
    perm = torch.randperm(len(index.votes), device=y.device, generator=rng)
    null = replace(index, votes=index.votes[perm])
    indices = (curve.CurveMemory(full, index), curve.CurveMemory(tree, index), curve.CurveMemory(tree, null),
               curve.CurveMemory(paths, index), tree, full)
    basic, votes, noise = paths.read(target), index.read(target), null.read(target)
    states = {}
    for key, index in zip(SOURCES, indices):
        if isinstance(index, curve.CurveMemory):
            aux = noise if key == "null" else votes
            terms = torch.cat((basic[:, :, :index.base.width], aux), -1)
        else:
            terms = basic[:, :, :index.width].contiguous()
        prior = ordered.SortedPrior.fit(index, target[:k], labels[0], seed, terms=terms[:k])
        if not torch.equal(prior.order, message.fold_order):
            raise ValueError("Fold rotations differ")
        scores = torch.cat((prior.active, prior.reader.apply(terms[k:])))
        states[key] = RowMessage(scores, k, .5, fold_order=prior.order)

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
        if name == "prioronly" or name.endswith("input"):
            adjusted = output + student.shift_
        else:
            adjusted = student._correct(query, output, msg.scores[k:])
        yield name, adjusted, cost, diag


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED,
           refs=(*SHARED, "routedresolution", "comboresolution", "bareresolution", "nullresolution",
                 "treeresolution", "orderedresolution"),
           files=(signal.__file__, memory.__file__, moments.__file__, ordered.__file__, branch.__file__, curve.__file__))
