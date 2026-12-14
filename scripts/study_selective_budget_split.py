"""Does projecting the correction back into score space prevent duplicate use?

    python scripts/study_selective_budget_split.py --name a276_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_budget_split.py --name a276_dev --summary split_276_dev --trace a220_trace

One context per arm, unchanged retrieval and deep support IDs. Only a
diagnostic for alignment views the counterfactual unmodified prediction.
Conditions match each other before and after subtracting the analytic term.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_budget_split as account
import _selective_signal as signal
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("only", "baredual", "late", "dual")
SETTINGS = {"split": (.75, False), "weak": (.75, True), "residual": (1., False)}
EXTRA = tuple(kind + suffix for kind in SETTINGS for suffix in ("", "raw")) + ("innovation", "prior")
RULES = SHARED + EXTRA + tuple("bare" + key for key in EXTRA)


# ---- Common K and prior, with and without extra column groups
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
    for columns in (True, False):
        extra = student._extra(target) if columns else None
        h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            active = model.prepare_repr_cache(h[:, :k].clone(), labels)

        def run(delta: Tensor | None) -> tuple[Tensor, dict]:
            def forward() -> Tensor:
                a, q = active, h[:, k:]
                with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                    if delta is not None:
                        a = (a.float() + delta[:, :k]).to(a.dtype)
                        q = (q.float() + delta[:, k:]).to(q.dtype)
                    return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

            logits, cost = ledger.measure(forward)
            return logits + student.shift_, cost

        prefix = "" if columns else "bare"
        prior, baseline = run(None)
        score = message.scores[k:]
        yield prefix + "prior", prior, baseline, {}
        yield "late" if columns else "only", .75 * prior + .25 * score, baseline, {}
        full, cost = run(message(h))
        yield prefix + "dual", .75 * full + .25 * score, cost, {}
        for kind, (base, gain) in SETTINGS.items():
            budget = account.SplitScore.build(h, message, base=base, gate=gain)
            update, cost = run(budget.delta)
            diagnostic = budget.diagnostics(update - prior)
            diagnostic.update(signal._relative(h, budget.delta, k))
            residual = kind == "residual"
            for corrected in (True, False):
                label = prefix + kind + ("" if corrected else "raw")
                yield label, budget.output(update, corrected, residual), cost, diagnostic
            if residual:
                yield prefix + "innovation", prior + .25 * (score - budget.predicted), baseline, {}
        del h, active


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "splitraw", "baresplitraw", "bareinnovation"),
           files=(signal.__file__, account.__file__))
