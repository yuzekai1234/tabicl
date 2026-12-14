"""Withhold a proposed hidden update if two shallow views disagree.

    python scripts/study_selective_repeatability.py --name a278_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_repeatability.py --name a278_dev --summary repeatability_278_dev --trace a220_trace

Keep the K IDs, folds, number of deep keys, and prior fixed. The
repeatability variants take only two half fits to estimate both terms.
Only the offline comparison constructs a third full-U reference. There is
no deep ensembling, and the q-th query cannot influence any other one.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_repeatability as shrink
import _selective_signal as signal
import study_selective_crossed_memory as halves
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_posterior import RowMessage
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("only", "baredual")
RULES = SHARED + ("bareresolution", "jointonly", "joint", "jointresolution", "marginal",
                  "residual", "probability", "signal", "local", "fullgate")


# ---- A matched comparison of empirical shrinkage and a fixed mixture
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
    omitted = student.groups_
    split = halves._parts(len(omitted.x), ids.device, seed)
    if len(omitted.x) % 2:
        missing = torch.ones(len(omitted.x), device=ids.device, dtype=torch.bool)
        missing[torch.cat(split)] = False
        split = (torch.cat((split[0], missing.nonzero().flatten())).sort().values, split[1])
    messages = {"f": message}
    for name, subset in zip(("a", "b"), split):
        fitted = FoldPrior.fit(
            omitted.x[subset], omitted.y[subset], c, seed, "wide", student.metric_steps,
            (target[:k], labels[0]),
        )
        if not torch.equal(message.fold_order, fitted.order):
            raise ValueError("Changed receiver folds")
        messages[name] = RowMessage(fitted.read(target, k), k, .5, fold_order=fitted.order)
        del fitted
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    combined = shrink._average(messages["a"], messages["b"])
    average = combined(h)
    full = message(h)
    weights = shrink.Repeatability.fit(h[0], messages["a"].scores, messages["b"].scores,
                                       combined.scores, k, combined.fold_order)
    diagnostics = {tag: float(getattr(weights, tag)[:k].mean())
                   for tag in ("marginal", "residual", "probability", "signal", "local")}
    for name in RULES:
        selected = message if name in (*SHARED, "bareresolution", "fullgate") else combined
        if name in ("only", "jointonly"):
            d = None
        elif name in ("bareresolution", "jointresolution"):
            d = signal._write(h, selected, "resolution")[0]
        elif name == "baredual":
            d = full
        elif name == "joint":
            d = average
        elif name == "fullgate":
            d = weights.apply(full, "residual")
        else:
            d = weights.apply(average, name)

        def forward() -> Tensor:
            a, q = active, h[:, k:]
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                if d is not None:
                    a = (a.float() + d[:, :k]).to(a.dtype)
                    q = (q.float() + d[:, k:]).to(q.dtype)
                return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

        raw, cost = ledger.measure(forward)
        notes = dict(diagnostics, fits=3 if name == "fullgate" else 1 if selected is message else 2)
        yield name, student._correct(query, raw, selected.scores[k:]), cost, notes


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "jointonly", "joint", "bareresolution"),
           files=(signal.__file__, halves.__file__, shrink.__file__))
