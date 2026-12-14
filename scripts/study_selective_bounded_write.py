"""Control worst-case displacement using only the support energy.

    python scripts/study_selective_bounded_write.py --name a283_dev --devices 0 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_bounded_write.py --name a283_dev --summary bounded_283_dev --trace a220_trace

Use the original message and change only the inverse. No user-set thresholds
based on measured quality. The robustness bound concerns the hidden update
and places no direct bound on ROC-AUC.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_signal as signal
import _selective_bounded_write as guarded
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("late", "dual", "baredual", "only")
EXTRA = ("resolution", *guarded.MODES)
RULES = SHARED + EXTRA + tuple("bare" + r for r in EXTRA)


# ---- Hold the output and the encoder input fixed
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
        for mode in ("off", "dual", *EXTRA):
            diag = {}
            if mode == "off":
                delta = None
                name = "late" if columns else "only"
            else:
                name = mode if columns else "bare" + mode
                if mode == "dual":
                    delta = message(h)
                elif mode == "resolution":
                    delta, diag = signal._write(h, message, mode)
                else:
                    delta = guarded._write(h, message, mode)
                diag.update(signal._relative(h, delta, k))

            def forward() -> Tensor:
                a, q = active, h[:, k:]
                with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                    if delta is not None:
                        a = (a.float() + delta[:, :k]).to(a.dtype)
                        q = (q.float() + delta[:, k:]).to(q.dtype)
                    return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

            output, cost = ledger.measure(forward)
            yield name, student._correct(query, output, message.scores[k:]), cost, diag
        del h, active


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "resolution", "bareresolution"),
           files=(signal.__file__, guarded.__file__))
