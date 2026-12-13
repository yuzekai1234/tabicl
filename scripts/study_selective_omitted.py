"""Hold U trees fixed and add wider multivariate or bivariate U retrieval.

    python scripts/study_selective_omitted.py --name a305_dev --devices 7 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_omitted.py --name a305_dev --summary omitted_305_dev --trace a220_trace

A305 fits both U-only and all-row evidence to diagnose performance effects.
Reported slot counts apply to each independent arm. Deployment timings need
a separate single-arm run without the other banks.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
from tabicl._model._anchor_posterior import RowMessage
import _selective_omitted as omitted
from tabicl._model._anchor_fold import FoldGeometry, FoldBank, _unmasked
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
SOURCES = (*omitted.SLICES, "restored", "smaller")
MODES = ("late", "resolution", "variance")
RULES = SHARED + ("bareresolution", "barevariance") + tuple(s + m for s in SOURCES for m in MODES)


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
    student.row_memory = "none"
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    keep = torch.ones(n, dtype=torch.bool, device=x.device)
    keep[ids] = False
    geo = FoldGeometry.fit(x[:n][keep], y[keep], c, seed, "wide", student.metric_steps, False)
    index = omitted.OmittedIndex.compile(geo)
    bank = FoldBank.build(geo, x[ids], y[ids])
    extras = omitted.PathExtras(index.base)
    states = memory._messages(bank, extras, query, dict(base=0, restored=extras.width))
    message = states["base"]
    basic = index.base.read(target)
    votes = _unmasked(index.index, None, target)
    for key in (*omitted.SLICES, "smaller"):
        mode, base = key, index.base
        if key == "smaller":
            mode, base = "complete", replace(index.base, separate=None, pairs=())
        view = replace(index, base=base, mode=mode)
        terms = torch.cat((basic[:, :, :base.width], votes[:, :, omitted.SLICES[mode]]), -1)
        prior = ordered.SortedPrior.fit(view, target[:k], labels[0], seed, terms=terms[:k])
        if not torch.equal(prior.order, message.fold_order):
            raise ValueError("Different calibration partition")
        scores = torch.cat((prior.active, prior.reader.apply(terms[k:])))
        states[key] = RowMessage(scores, k, .5, fold_order=prior.order)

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
        elif name.endswith("resolution"):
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
        diag.update(index.diagnostics())
        adjusted = .75 * (output + student.shift_) + .25 * msg.scores[k:]
        yield name, adjusted, cost, diag


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED,
           refs=(*SHARED, "branchresolution", "completeresolution", "completevariance", "bareresolution",
                 "restoredresolution"),
           files=(signal.__file__, memory.__file__, moments.__file__, ordered.__file__, branch.__file__, omitted.__file__))
