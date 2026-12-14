"""A fixed sparse dictionary of univariate and bivariate label statistics.

    python scripts/study_selective_key_memory.py --name a261_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_key_memory.py --name a261_dev --summary keys_261_dev --trace a220_trace

Post-lock mechanism study on A800. All memory keys are fitted on U, and
calibration follows the frozen half-fold scheme. The network only processes
one K-row context per arm. Timings of this shared-computation study cannot
be used to claim end-to-end speedups.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_signal as signal
import _selective_key_memory as memory
from tabicl._model._anchor_fold import FoldGeometry, FoldBank
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("late", "dual", "baredual", "only")
MODES = {
    "off": ("base", "off"),
    "dual": ("base", "dual"),
    "resolution": ("base", "resolution"),
    "axis": ("axis", "resolution"),
    "pairlate": ("pairs", "off"),
    "pairdual": ("pairs", "dual"),
    "pairresolve": ("pairs", "resolution"),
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
    # Compile the same geometric bank once for the three calibration widths.
    student.row_memory = "none"
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    omitted = student.groups_
    geo = FoldGeometry.fit(omitted.x, omitted.y, c, seed, "wide", student.metric_steps, False)
    bank = FoldBank.build(geo, x[ids], y[ids])
    keys = memory.KeyMemory.fit(omitted.x, omitted.y, c)
    widths = dict(base=0, axis=len(keys.columns), pairs=len(keys.keys))
    messages = memory._messages(bank, keys, query, widths)
    # All modes use the standard 75/25 mix with their own calibrated logits.
    extra_stats = dict(top_gain=float(keys.gain.max()), keys=len(keys.keys),
                       key_mib=sum(t.nbytes for t in keys.tensors()) / 2**20)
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
            diag.update(extra_stats)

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
           files=(signal.__file__, memory.__file__))
