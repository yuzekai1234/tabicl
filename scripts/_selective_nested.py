"""Compare real K to its N superset while holding the added scores exactly fixed.

Use with measure_selective_nested.py. The overlay arm restores the omitted
rows as genuine deep keys with their native labels. It never fabricates a
vote for an omitted label from a tree that saw that row. K-group scores and
query scores use the same one-index estimate as the production classifier.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import Tensor

import _selective_dense_reader as enhanced
from _selective_fixed_teacher import _subset
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Each method has its own complete fit and exactly one neural prediction
POINTS = ("dense", "dual", "baredual", "carry", "overlay", "fullblend", "fullwrite")
SMALL = ("dual", "baredual", "carry")


def _budget(point: str, n: int, q: int) -> dict:
    if point not in POINTS or n < 8 or q < 1:
        raise ValueError("Invalid nested experiment")
    k = (n + 3) // 4
    slots = k if point in SMALL else n
    encoded = k if point in ("dual", "baredual") else n
    tree = int(point != "dense")
    extra = int(point == "fullwrite")
    return dict(
        selected=k if tree else n, deep=slots, encoded=encoded, probes=0, summaries=0,
        support_updates=12 * slots, query_updates=12 * q, pairs=12 * slots * (slots + q),
        banks=tree + extra * 4, geometry=tree * (n - k) + extra * 3 * n,
        shallow_k=tree * k + extra * n, shallow_q=(tree + 4 * extra) * q,
    )


def _expand(delta: Tensor, n: int, ids: Tensor) -> Tensor:
    """Place the same update on K and Q, adding exactly zero to the other positions."""
    k = len(ids)
    if (delta.ndim != 3 or delta.size(0) != 1 or delta.size(1) <= k or k >= n
            or not k or ids.ndim != 1 or ids.dtype != torch.long or len(ids.unique()) != k
            or ids.min() < 0 or ids.max() >= n):
        raise ValueError("Expected a complete K+Q update and distinct support positions")
    out = delta.new_zeros((1, n + delta.size(1) - k, delta.size(2)))
    out[:, ids] = delta[:, :k]
    out[:, n:] = delta[:, k:]
    return out


def _stamp(h: Tensor, delta: Tensor, prior: Tensor) -> str:
    """Capture full bit patterns in the warmup only, before native label addition."""
    digest = hashlib.sha256()
    for x in (h, delta, prior):
        digest.update(str((x.dtype, x.shape)).encode())
        digest.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def _predict(
    student: AnchorClassifier, point: str, test, evidence: dict, verify: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predict in one context and retain a diagnostic before prior correction."""
    if point in ("dual", "dense"):
        return student.predict_proba(test), None
    model, engine = student.engine_.model_, student.engine_
    config, ids = engine.inference_config_, student.ids_
    x, y, query = student.support_, student.labels_, student._query(test)
    n, k, q, c = len(y), len(ids), len(query), engine.n_classes_
    if (k != (n + 3) // 4 or len(student.probes_) or student.precision_ != "first"
            or point not in POINTS):
        raise ValueError("Quarter budget and no extra probes required")
    selected = torch.cat((x[ids], query))
    all_rows = torch.cat((x, query)) if point != "baredual" else None
    labels = y[ids] if point in SMALL else y
    if point in ("fullblend", "fullwrite"):
        prior = student.posterior_.read(query)
    else:
        message = student._message(selected, k)
        prior = message.scores[k:]
    extra, changes = None, None
    if point == "fullwrite":
        blocks = enhanced._build(
            engine, student.model_path, all_rows, y, student.sample_seed, student.repeats_ is not None,
        )
        extra = enhanced._join(n, q, [(a.ids, a.extra) for a in blocks])[None]
    raw = selected if point == "baredual" else all_rows
    target = y[ids] if point == "baredual" else y
    h = tiled_rows(model, raw[None], target[None], config, "first", extra_groups=extra)
    if point == "fullwrite":
        changes = enhanced._write(blocks, h, n)
    elif point == "baredual":
        changes = message(h)
    elif point in ("carry", "overlay"):
        small = _subset(h, n, ids)
        delta = message(small)
        if verify:
            evidence["input_sha"] = _stamp(small, delta, prior)
        if point == "carry":
            h, changes = small, delta
        else:
            changes = _expand(delta, n, ids)

    predictor = model.icl_predictor
    m = len(labels)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        keys = predictor.prepare_repr_cache(h[:, :m].clone(), labels[None])
        test_h = h[:, m:]
        if changes is not None:
            keys = (keys.float() + changes[:, :m]).to(keys.dtype)
            test_h = (test_h.float() + changes[:, m:]).to(test_h.dtype)
        logits = read_context(predictor, keys, test_h, c)[0].float() / engine.softmax_temperature
    order = next(iter(engine.ensemble_generator_.class_shuffles_.values()))[0]
    output = logits + student.shift_ if point in SMALL else logits
    probs = (.75 * output + .25 * prior).softmax(1).cpu().numpy()[:, order]
    # This separate decoding requires no extra neural pass. Only compute
    # outside the timed reps to leave their CPU transfer budget unchanged.
    control = None
    if verify and point == "carry":
        control = (.75 * logits + .25 * prior).softmax(1).cpu().numpy()[:, order]
    return probs, control
