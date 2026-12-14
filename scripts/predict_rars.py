"""One-block RARS classification on A800. No benchmark identity, cache or query targets required.

    # Activate tabicl and set PYTHONPATH to src, scripts and the local vendor directory.
    from predict_rars import predict_rars
    result = predict_rars(X_train, y_train, X_query, seed=17, recipe="union")
    y_pred = result.classes[result.probabilities.argmax(1)]

The default main recipe is the locked dual likelihood. For two-digit tasks
use fixed class summation by default. Ordered weighted neighborhood sums are
also used for compact recipes by default, per the reproducibility report. Deep
computation is called once per required native digit. No control run is made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import _rars_rei_recipe as joint
from _rars_compact_score import VARIANTS, _groups, metric
from _rars_frame_write import write_frame
from _rars_shells import cells
from _rars_value_fit import Readout, pooled
from _rars_value_fixed import fixed_components, marginal
from _rars_value_read import Work, measurements
from _rars_value_selection import select
from _rars_value_write import Head, components, decode, encoded, prior
from _selective_flop_context import Context
from predict_rars_value import Prediction, _evidence
from study_rars_compact import bank_inputs
from study_rars_joint import _views
from study_rars_value import receiver_order
from study_selective_bound import _bounded

RECIPES = ("main", "cat", "frame", "union", *VARIANTS.keys())
ARMS = ("raw", "prior", "write", "late", "proposed", "direct")


# ---- Estimate only the groups used by the requested single-calibration recipe
class _FixedHead(Head):
    def project(self, p: Tensor) -> Tensor:
        return marginal(self, p)


def _compact(
    x: Tensor, labels: Tensor, q: Tensor, c: int, ids: Tensor, seed: int, recipe: str, fixed: bool,
) -> tuple[Readout, Tensor]:
    source = {"frame": "compact", "union": "forest"}.get(recipe, recipe)
    pattern, trees = VARIANTS[source]
    required = "".join(pattern)
    raw, u, dest, folds = bank_inputs(x, labels, q, ids, seed)

    def observe(a: Tensor, y: Tensor, b: Tensor) -> list[Tensor]:
        use = "GCEB" + ("R" if "R" in required else "") + trees
        if "V" not in required:
            use += "N"
        signals = measurements(a, y, b, c, seed, use, Work())
        if "V" in required:
            signals.update(metric(a, y, b, c, seed, ordered=fixed))
        if "H" in required:
            signals["H"] = cells(a, y, b, c)["H"]
        return _groups(signals, pattern, trees)

    active = observe(raw, u, dest)
    omitted = [t.new_empty(len(u), c, t.size(2)) for t in active]
    for i, receiver in enumerate(folds):
        fit = torch.cat([indices for j, indices in enumerate(folds) if i != j])
        for slot, observations in zip(omitted, observe(raw[fit], u[fit], raw[receiver]), strict=True):
            slot[receiver] = observations
    order = receiver_order(ids, seed)
    whole = observe(x, labels, q)
    if recipe == "union":
        return joint.calibrate(labels[ids], u, order, [active, omitted, whole]), order
    field = pooled(labels[ids], u, order, active, omitted, whole)
    if not trees:
        field = Readout(field.logits, field.parts[..., :-1])
    return field, order


# ---- One frozen pass. All ablations have identical support and class coding.
@torch.no_grad()
def predict_rars(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    seed: int = 17,
    *,
    recipe: str = "main",
    arm: str = "proposed",
    fixed: bool = True,
) -> Prediction:
    """Predict a nonempty query block using a quarter of the training rows for ICL.

    Parameters
    ----------
    x, y : pandas.DataFrame, numpy.ndarray
        Training table and labels. Requires a feasible quarter-sized class cover
        and nondegenerate training folds for estimators that use tree models.
    query : pandas.DataFrame
        Unlabeled input with the same columns in the same order as x.
    seed : int
        Actual 31-bit draw seed. For benchmark replay use the seed column of draws.csv.
    recipe : str
        main and cat use two likelihoods. compact, lean, nonparametric, forest,
        without_shell and plain are predeclared single-likelihood comparisons.
        frame writes compact group contributions in shared original-class coordinates.
        union applies the shared augmented inverse to dual-tree evidence.
    arm : str
        raw, prior, write, late, proposed or direct. Both late and proposed
        use the identical shallow score and fixed weight 0.60.
    fixed : bool
        Use fixed reductions for repeated digit labels and weighted neighborhood
        votes. False uses the original CUDA accumulation with potential roundoff drift.

    Returns
    -------
    Prediction
        Original class vocabulary, probabilities, sorted training positions,
        unnormalized scores and number of native ICL passes.
    """
    y = np.asarray(y)
    if y.ndim != 1 or len(x) != len(y) or not len(query) or not x.columns.equals(query.columns):
        raise ValueError("Expected aligned training labels and a nonempty query block with matching columns")
    if recipe == "union" and not fixed:
        raise ValueError("The joint recipe requires fixed reduction order")
    if arm not in ARMS or recipe not in RECIPES or not 0 <= seed < 2**31:
        raise ValueError(("Unknown intervention, recipe, or invalid seed", arm, recipe, seed))
    classes, codes = np.unique(y, return_inverse=True)
    c = len(classes)
    if not 2 <= c <= 100 or (len(x)+3)//4 < max(4, c):
        raise ValueError("The quarter-sized context must be able to cover 2 to 100 training classes")
    with _bounded():
        old = _views(x, y, query, classes)
        t = old[0][0]
        labels = torch.as_tensor(codes, device=t.x.device, dtype=torch.long)
        ids = select(t.x.float(), labels, seed).ids
        views = encoded(old, labels, c)
        write = arm in ("proposed", "write")
        fuse = arm in ("proposed", "late")
        if write or fuse or arm == "direct":
            args = (t.x.float(), labels, t.query.float(), c, ids, seed)
            if recipe in ("main", "cat"):
                field, order = _evidence(*args, "TX" if recipe == "main" else "T")
            else:
                field, order = _compact(*args, recipe, fixed)
            if write and recipe == "union":
                evidence = joint.categorical(labels, labels[ids], field, order)
            elif write:
                p = (field.logits - prior(labels, labels[ids], c)).softmax(1)
        cls, render = (_FixedHead, fixed_components) if fixed and c > 10 else (Head, components)
        heads, scores = [], []
        if arm == "direct":
            logits = field.logits[len(ids):]
        else:
            for table, mapping in views:
                ctx = Context(table, ids)
                head = cls(table, mapping, ctx, t.x.new_empty(0))
                change = None
                if write and recipe == "union":
                    change = joint.update(ctx.hidden[0], evidence)[None]
                elif write and recipe == "frame":
                    change = write_frame(head, labels[ids], p, field.parts, order)[None]
                elif write:
                    mean, residual = render(head, labels[ids], p, field.parts, order)
                    change = .25 * (mean + residual)[None]
                score = ctx.evaluate(change).logits
                if arm != "raw":
                    score = score + prior(table.y, table.y[ids], table.c)
                heads.append(head)
                scores.append(score)
            if fuse:
                weight = joint.CLASS_WEIGHT if recipe == "union" else .60
                logits = decode(heads, scores, field.logits[len(ids):], weight)
            else:
                logits = sum(s[:, h.mapping] for s, h in zip(scores, heads))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite prediction")
        return Prediction(classes, logits.softmax(1).cpu().numpy(), ids.cpu().numpy(), logits.cpu().numpy(), len(heads))
