"""Can the receiving row gain be checked on separate support labels?

    python scripts/study_selective_transfer_gate.py --name a270_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_transfer_gate.py --name a270_dev --summary gate_270_dev --trace a220_trace

Explore after first transfer. Split an existing calibration fold into readout
and audit subsets, without setting aside additional deep rows. Keep the original
full-calibration evidence and 75/25 mixture except for the explicit mix controls.
All alternatives have the same ordered IDs and one context.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import _selective_transfer_gate as adaptive
import _selective_signal as signal
import _selective_key_memory as memory
import _selective_moments as global_stats
from tabicl._model._anchor_fold import FoldGeometry, FoldBank
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("late", "dual", "baredual", "only")
MODES = ("off", "dual", "resolution", "marginal", "conditional", "coefficient", "guard", "mixguard")
RULES = SHARED + tuple(
    prefix + name for prefix in ("", "bare") for name in MODES if name not in ("off", "dual")
) + tuple("bareunion" + name for name in MODES)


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
    keys = memory.KeyMemory.fit(omitted.x, omitted.y, c)
    stats = global_stats.ClassMoments.fit(omitted.x, omitted.y, c)
    evidence = global_stats.GlobalEvidence(stats, keys.prior, keys)
    messages = memory._messages(bank, evidence, query, dict(base=0, union=evidence.width))
    audits = {
        "base": adaptive.Audit.build(bank, messages["base"].fold_order, c),
        "union": adaptive.Audit.build(bank, messages["union"].fold_order, c, evidence.read(bank.x)),
    }
    for columns in (True, False):
        extra = student._extra(target) if columns else None
        h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            active = model.prepare_repr_cache(h[:, :k].clone(), labels)
        for source in (("base",) if columns else ("base", "union")):
            message = messages[source]
            gain = audits[source].estimate(h[0, :k])
            prefix = "" if columns else "bare" if source == "base" else "bareunion"
            original = message(h)
            for mode in MODES:
                name = prefix + mode
                if mode == "off" and source == "base":
                    name = "late" if columns else "only"
                diag = {key: float(value[-1]) for key, value in vars(gain).items()}
                if mode in ("off", "mixguard"):
                    delta = None
                elif mode == "dual":
                    delta = original
                elif mode == "resolution":
                    delta, values = signal._write(h, message, "resolution")
                    diag.update(values)
                else:
                    rule = "conditional" if mode == "guard" else mode
                    delta = gain.weights(rule, message) * original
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
                mix = .25 * gain.reliability[-1] if mode in ("guard", "mixguard") else .25
                yield name, (1. - mix) * (output + student.shift_) + mix * message.scores[k:], cost, diag
        del h, active


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "bareresolution", "bareunionoff"),
           files=(signal.__file__, memory.__file__, global_stats.__file__, adaptive.__file__))
