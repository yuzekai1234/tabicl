"""Small interface for the frozen joint recipe. No benchmark keys or outcomes.

    # On A800 with the sources on PYTHONPATH
    from predict_rars_frozen import classify, regress
    labels = classify(x, y, query, seed=17)
    # For a continuous training table
    means = regress(train, target, test, seed=17, n_estimators=8)

export_rars_inference.py bundles these entry points with the exact functions
they call, excluding experiment drivers. One process per visible GPU. The
temporary attention guard is process-wide and unsuitable for concurrent calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_reg_data import Table, file_hash
from _rars_reg_model import Frozen, select_rows, views
from _rars_reg_reader import evidence
from _rars_unified import EvidenceField
from _rars_value_fixed import marginal
from _rars_value_selection import select
from _rars_value_write import decode, encoded, prior
from predict_rars import _compact
from predict_rars_continuous import _endpoint
from predict_rars_value import Prediction
from study_selective_bound import _Functions
from tabicl._model import attention
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Match the public classification engine without the benchmark scoring or cost hooks
CLASS_MODEL = Path(os.environ.get(
    "RARS_CLASSIFIER", "/data/yzk/tableicl/checkpoints/official/tabicl-classifier-v2-20260212.ckpt",
))
CLASS_HASH = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


@lru_cache(maxsize=2)
def _check(path: Path, length: int, changed: int) -> None:
    if file_hash(path) != CLASS_HASH:
        raise ValueError("Unexpected frozen classification weights")


@dataclass
class _Input:
    x: Tensor
    y: Tensor
    query: Tensor
    c: int
    clf: object


@dataclass
class _Head:
    table: _Input
    mapping: Tensor

    def project(self, probabilities: Tensor) -> Tensor:
        """Reduce multiple classes to one digit in fixed order."""
        return marginal(self, probabilities)


def _views(x: pd.DataFrame, y: np.ndarray, q: pd.DataFrame, classes: np.ndarray) -> list[tuple[_Input, Tensor]]:
    stat = CLASS_MODEL.stat()
    _check(CLASS_MODEL, stat.st_size, stat.st_mtime_ns)
    c = len(classes)
    index = np.searchsorted(classes, y)
    # Preserve the original view construction before replacing the two class maps.
    parts = [np.arange(c)]
    if c > 10:
        code = np.random.default_rng(42).permutation(c)
        radix = int(np.ceil(np.sqrt(c)))
        parts = [code // radix, code % radix]
    result = []
    for d in parts:
        target = y if c <= 10 else d[index].astype(str)
        base = AnchorClassifier.from_budget(CLASS_MODEL, len(y), sample_seed=17, device="cuda:0")
        base.fit(x, target)
        clf = base.engine_
        table = _Input(base.support_, base.labels_, base._query(q), clf.n_classes_, clf)
        if (base.precision_ != "first" or base.preprocessing != "codes"
                or base.n_contexts_ != 1 or base.posterior_ is not None):
            raise ValueError("Unexpected classification preprocessing")
        native = next(iter(clf.ensemble_generator_.class_shuffles_.values()))[0]
        order = native if c <= 10 else native[np.searchsorted(clf.classes_, d.astype(str))]
        mapping = torch.as_tensor(order, device=table.x.device, dtype=torch.long)
        if not torch.equal(table.y.long(), mapping[index]):
            raise ValueError("Incompatible class mapping")
        result.append((table, mapping))
    return result


def _forward(table: _Input, ids: Tensor, field: EvidenceField | None, correct: bool) -> Tensor:
    engine = table.clf
    model, cfg = engine.model_, engine.inference_config_
    predictor = model.icl_predictor
    rows = torch.cat((table.x[ids], table.query))
    target, k = table.y[ids][None], len(ids)
    h = tiled_rows(model, rows[None], target, cfg, "first")
    with torch.autocast(h.device.type, enabled=cfg.ICL_CONFIG.use_amp):
        a = predictor.prepare_repr_cache(h[:, :k].clone(), target)
    change = None if field is None else recipe.update(h[0], field)[None]
    with torch.autocast(h.device.type, enabled=cfg.ICL_CONFIG.use_amp):
        z = h[:, k:]
        if change is not None:
            a = (a.float()+change[:, :k]).to(a.dtype)
            z = (z.float()+change[:, k:]).to(z.dtype)
        score = read_context(predictor, a, z, table.c)[0].float()/engine.softmax_temperature
    return score+prior(table.y, table.y[ids], table.c) if correct else score


@torch.no_grad()
def classify(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    *,
    seed: int = 17,
    arm: str = "proposed",
) -> Prediction:
    """Predict a nonempty block using the locked categorical reader and class maps.

    Parameters
    ----------
    x, y : pandas.DataFrame, numpy.ndarray
        Training rows and original class labels (2 to 100 classes).
    query : pandas.DataFrame
        Unlabeled query rows in the training schema.
    seed : int
        Actual table-level sampling seed.
    arm : str
        proposed, late, write, raw, prior, or direct. Only proposed and late
        mix with the identical 0.60 calibrated output.

    Returns
    -------
    Prediction
        Classes, probabilities, support positions, logits and native pass count.
    """
    y = np.asarray(y)
    if y.ndim != 1 or len(x) != len(y) or not len(query) or not x.columns.equals(query.columns):
        raise ValueError("Use aligned labels and nonempty query rows in the original schema")
    if arm not in {"proposed", "late", "write", "raw", "prior", "direct"} or not 0 <= seed < 2**31:
        raise ValueError("Invalid classification arm or seed")
    classes, codes = np.unique(y, return_inverse=True)
    c = len(classes)
    if not 2 <= c <= 100 or (len(x)+3)//4 < max(4, c):
        raise ValueError("Need at least four selected rows and full class coverage")
    with patch.object(attention, "F", _Functions):
        original = _views(x, y, query, classes)
        t = original[0][0]
        labels = torch.as_tensor(codes, device=t.x.device, dtype=torch.long)
        ids = select(t.x.float(), labels, seed).ids
        heads = [_Head(a, mapping) for a, mapping in encoded(original, labels, c)]
        field = None
        if arm not in {"raw", "prior"}:
            read, order = _compact(t.x.float(), labels, t.query.float(), c, ids, seed, "union", True)
            if arm in {"write", "proposed"}:
                field = recipe.categorical(labels, labels[ids], read, order)
        if arm == "direct":
            logits = read.logits[len(ids):]
            passes = 0
        else:
            scores = [_forward(head.table, ids, field, arm != "raw") for head in heads]
            passes = len(scores)
            if arm in {"proposed", "late"}:
                logits = decode(heads, scores, read.logits[len(ids):], recipe.CLASS_WEIGHT)
            else:
                logits = sum(s[:, h.mapping] for s, h in zip(scores, heads, strict=True))
    if not torch.isfinite(logits).all() or len(ids) != (len(y)+3)//4:
        raise ValueError("Invalid output or context budget")
    return Prediction(classes, logits.softmax(1).cpu().numpy(), ids.cpu().numpy(), logits.cpu().numpy(), passes)


# ---- Exactly one forward and one width per native regression view
@torch.no_grad()
def regress(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    *,
    seed: int = 17,
    n_estimators: int = 1,
    engine: Frozen | None = None,
) -> np.ndarray:
    """Predict the continuous mean with the deployed single-pass readout.

    Parameters
    ----------
    x, y : pandas.DataFrame, numpy.ndarray
        Training rows and finite continuous labels.
    query : pandas.DataFrame
        Unlabeled query rows in the original schema.
    seed : int
        Actual table-level sampling seed.
    n_estimators : int
        Views requested before the estimator applies its native width limit.
    engine : Frozen, optional
        Reuse an immutable regression backbone in a dedicated process.
    """
    if n_estimators < 1 or not 0 <= seed < 2**31:
        raise ValueError("Invalid view count or seed")
    table = Table(x, np.asarray(y, dtype=np.float64), query)
    ids = select_rows(table.y, (len(y)+3)//4, seed)
    read = evidence(table, ids, seed)
    confidence = recipe.confidence(table.y[ids], read)
    frozen = engine or Frozen()
    parts = []
    for view in views(table, ids, n_estimators):
        ctx = frozen.encode(view)
        field = recipe.continuous(view.mean, view.scale, read, confidence)
        delta = recipe.update(ctx.hidden[0], field, lam=recipe.REAL_LAMBDA)
        parts.append(ctx.statistics(delta[None]))
        del ctx
    prediction, width = _endpoint(parts)
    result = recipe.combine(prediction, recipe.weight(width, read), read)
    if not np.isfinite(result).all() or result.shape != (len(query),):
        raise ValueError("Nonfinite or misaligned prediction")
    return result
