"""One-shot inference for the locked RARS classifier on A800.

After activating tabicl and putting src and scripts on PYTHONPATH:

    from predict_rars_value import predict_rars
    result = predict_rars(X_train, y_train, X_query, seed=17)
    labels = result.classes[result.probabilities.argmax(1)]

This entry point takes no query outcomes, dataset name, split, baseline, cache,
development data or result path. Use a single visible GPU. As in the original
paper driver, the model path is OFFICIAL in eval_selective.py. Input y can be
numeric or string. The official data loader supplies string labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from _rars_value_fit import Readout, calibrate
from _rars_value_read import Work, groups, held_out, measurements
from _rars_value_selection import select
from _rars_value_write import Head, components, decode, encoded, prior
from _selective_flop_context import Context
from study_rars_joint import _views
from study_selective_bound import _bounded


@dataclass(frozen=True)
class Prediction:
    """Probabilities in original class order and the ordered training positions used for deep inference."""

    classes: np.ndarray
    probabilities: np.ndarray
    indices: np.ndarray
    logits: np.ndarray
    native_passes: int


# ---- Only the requested estimator is run
def _evidence(
    x: Tensor, y: Tensor, query: Tensor, c: int, ids: Tensor, seed: int, trees: str,
) -> tuple[Readout, Tensor]:
    mask = torch.ones(len(y), device=y.device, dtype=torch.bool)
    mask[ids] = False
    u = y[mask]
    gen = torch.Generator(device=y.device).manual_seed(seed + 143)
    order = torch.randperm(len(ids), device=y.device, generator=gen)
    cost = Work()
    pattern = "GNCERB" + trees
    active = measurements(x[mask], u, torch.cat((x[ids], query)), c, seed, pattern, cost)
    oof = held_out(x[mask], u, c, seed, pattern, cost)
    whole = measurements(x, y, query, c, seed, pattern, cost)
    inputs = [groups(d, "GNCERB", trees) for d in (active, oof, whole)]
    return calibrate(y[ids], u, order, *inputs).combine(), order


@torch.no_grad()
def predict_rars(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    seed: int = 17,
    *,
    arm: str = "proposed",
    extra_trees: bool = True,
) -> Prediction:
    """Predict one uncached block using a quarter of the observed training rows.

    Parameters
    ----------
    x, query : pandas.DataFrame
        Training and query features with identical columns in identical order.
    y : array-like
        Training labels only. Each retained class must be represented in training.
    seed : int
        Actual draw seed. To reproduce the benchmark, use the seed column of draws.csv.
        The trial column is the input to the benchmark's per-table seed derivation.
    arm : str
        proposed, late, write, prior, raw, or direct. The default performs one
        frozen ICL pass per native label head, without a preliminary baseline pass.
    extra_trees : bool
        Set False only for the paired single-CatBoost control.

    Returns
    -------
    Prediction
        Original vocabulary, predictions, real row indices, logits and number of ICL passes.
    """
    y = np.asarray(y)
    if y.ndim != 1 or len(x) != len(y) or not len(query) or not x.columns.equals(query.columns):
        raise ValueError("Expected aligned training labels and a nonempty query block with matching columns")
    if arm not in ("proposed", "late", "write", "prior", "raw", "direct"):
        raise ValueError(arm)
    if not 0 <= seed < 2**31:
        raise ValueError("Use a nonnegative 31-bit seed")
    classes, codes = np.unique(y, return_inverse=True)
    c = len(classes)
    if not 2 <= c <= 100 or (len(x)+3)//4 < max(4, c):
        raise ValueError("The quarter-budget evaluation requires 2 to 100 classes and feasible support")
    with _bounded():
        views = _views(x, y, query, classes)
        t = views[0][0]
        labels = torch.as_tensor(codes, device=t.x.device, dtype=torch.long)
        ids = select(t.x.float(), labels, seed).ids
        k = len(ids)
        native = encoded(views, labels, c)
        write = arm in ("proposed", "write")
        fusion = arm in ("proposed", "late")
        if write or fusion or arm == "direct":
            field, order = _evidence(t.x.float(), labels, t.query.float(), c, ids, seed, "TX" if extra_trees else "T")
            if write:
                prob = (field.logits - prior(labels, labels[ids], c)).softmax(1)
        heads, scores = [], []
        if arm == "direct":
            logits = field.logits[k:]
        else:
            for table, mapping in native:
                ctx = Context(table, ids)
                head = Head(table, mapping, ctx, t.x.new_empty(0))
                delta = None
                if write:
                    mu, factor = components(head, labels[ids], prob, field.parts, order)
                    delta = .25 * (mu + factor)[None]
                score = ctx.evaluate(delta).logits
                if arm != "raw":
                    score = score + prior(table.y, table.y[ids], table.c)
                heads.append(head)
                scores.append(score)
            if fusion:
                logits = decode(heads, scores, field.logits[k:], .60)
            else:
                logits = sum(s[:, h.mapping] for s, h in zip(scores, heads))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite native score")
        return Prediction(classes, logits.softmax(1).cpu().numpy(), ids.cpu().numpy(), logits.cpu().numpy(), len(heads))
