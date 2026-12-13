"""Add small label dictionaries for individual features or their conditional residuals.

    python scripts/study_selective_contrasts.py --name a281_dev --devices 1 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_contrasts.py --name a281_dev --summary contrasts_281_dev --trace a220_trace

Fix all K IDs, encoder inputs, folds, label corrections and deep costs.
Conditioning is estimated from U features only. Check both the pure output
intervention and the same hidden write strength. Post-transfer exploration.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_signal as signal
import _selective_key_memory as memory
import _selective_contrasts as oblique
from tabicl._model._anchor_fold import FoldGeometry, FoldBank
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("late", "dual", "baredual", "only")
DIRECTIONS = ("original", "conditional", "mixed")
MODES = {
    "off": ("base", "off"),
    "dual": ("base", "dual"),
    "resolution": ("base", "resolution"),
    **{kind + suffix: (kind, rule) for kind in DIRECTIONS for suffix, rule in
       (("late", "off"), ("dual", "dual"), ("resolve", "resolution"))},
}
RULES = SHARED + tuple(
    prefix + name for prefix in ("", "bare") for name in MODES if name not in ("off", "dual")
)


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
    # Compile the same geometric bank once for all calibration widths.
    student.row_memory = "none"
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    omitted = student.groups_
    geo = FoldGeometry.fit(omitted.x, omitted.y, c, seed, "wide", student.metric_steps, False)
    bank = FoldBank.build(geo, x[ids], y[ids])
    messages, details = {}, {"base": {}}
    for kind in DIRECTIONS:
        lookup = oblique.Histogram.fit(omitted.x, omitted.y, c, seed, kind)
        plan = {kind: lookup.width}
        if not messages:
            plan["base"] = 0
        messages.update(memory._messages(bank, lookup, query, plan))
        details[kind] = dict(gain=float(lookup.gains.max()), width=lookup.width,
                             conditional=int((lookup.selected >= x.size(1)).sum()) if kind == "mixed" else None,
                             bytes=sum(t.nbytes for t in lookup.tensors()))
    for columns in (True, False):
        extra = student._extra(target) if columns else None
        h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            active = model.prepare_repr_cache(h[:, :k].clone(), labels)
        for tag, (source, mode) in MODES.items():
            message = messages[source]
            name = tag if columns else "bare" + tag
            if tag == "off":
                name = "late" if columns else "only"
            diag = {}
            if mode == "off":
                delta = None
            elif mode == "dual":
                delta = message(h)
            else:
                delta, diag = signal._write(h, message, mode)
            diag.update(details[source])

            def forward() -> Tensor:
                a, q = active, h[:, k:]
                with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                    if delta is not None:
                        a = (a.float() + delta[:, :k]).to(a.dtype)
                        q = (q.float() + delta[:, k:]).to(q.dtype)
                    return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

            output, cost = ledger.measure(forward)
            yield name, .75 * (output + student.shift_) + .25 * message.scores[k:], cost, diag
        del h, active


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "resolution", "bareresolution"),
           files=(signal.__file__, memory.__file__, oblique.__file__))
