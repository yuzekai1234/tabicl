"""Frozen continuous RARS with joint residual evidence injection.

Use on A800 with PYTHONPATH=src:.:scripts. See docs/rars_unified_protocol.md.
    from predict_rars_continuous import predict_rars
    mean = predict_rars(X_train, y_train, X_query, seed=17, n_estimators=8)

The public method runs only one ICL pass per view. The paired mode is an
experiment with separately billed controls. It has no test labels or task ID.
"""

from __future__ import annotations

from collections import Counter
import hashlib

import numpy as np
import pandas as pd
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import Table
from _rars_reg_model import Context, Frozen, select_rows, stages, views
from _rars_reg_reader import Evidence, evidence, fuse, innovation
from _rars_reg_run import Prediction
from _selective_shallow_flops import ReaderMeter


# ---- Treatments use identical U, refit, features, labels and backbone
ABLATIONS = (*recipe.COMPONENTS, "linear", "common_lambda")
BASIC = ("subset", "reader", "prior", "write", "late", "proposed", "fixed", "matched")
LEGACY = ("previous", "previous_write", "previous_late", "previous_matched", "previous_current",
          "previous_fixed", "new_old_fusion", "new_old_fixed")
ARMS = BASIC + LEGACY + ABLATIONS + tuple(t+"_fixed" for t in ABLATIONS) + tuple(t+"_write" for t in ABLATIONS)


def _array(a: np.ndarray | torch.Tensor) -> bytes:
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return str((a.shape, a.dtype.str)).encode() + np.ascontiguousarray(a).tobytes()


def digest(*items: np.ndarray | torch.Tensor) -> str:
    """Digest ordered rows, views or evidence including shape and representation."""
    h = hashlib.sha256()
    for a in items:
        h.update(_array(a))
    return h.hexdigest()


def _message(
    ctx: Context, read: Evidence, confidence: float, variant: str,
) -> tuple[torch.Tensor, Counter]:
    if variant == "previous":
        z = read.coordinates(ctx.view.mean, ctx.view.scale)
        d, cost = innovation(ctx.hidden, z, read.order)
        return (.5 * confidence) * d, Counter(cost)
    meter = ReaderMeter()
    arm = variant if variant in recipe.COMPONENTS else "proposed"
    lam = recipe.LAMBDA if variant == "common_lambda" else recipe.REAL_LAMBDA
    with meter.phase("write"):
        field = recipe.continuous(ctx.view.mean, ctx.view.scale, read, confidence, linear=variant == "linear")
        d = recipe.update(ctx.hidden[0], field, arm, lam=lam)
    if not torch.isfinite(d).all():
        raise ValueError(("Invalid update", variant))
    return d[None], Counter(meter.report()["total"])


def _endpoint(
    rows: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    return np.mean([p for p, _ in rows], axis=0), np.sqrt(np.mean([s**2 for _, s in rows], axis=0))


def _record(
    means: dict[str, np.ndarray], bills: dict[str, dict], state: dict[str, tuple], base: dict,
    changes: dict[str, Counter], read: Evidence, notes: dict, paired: bool,
) -> None:
    """Separate native calls, refits, pre-ICL inversion and counterfactual donor passes."""
    partial = read.costs["omitted"]["matmul"] + read.costs["calibration"]["matmul"]
    complete = partial + read.costs["refit"]["matmul"]
    extra = base["icl"] + base["decoder"]

    def put(
        name: str, estimate: np.ndarray, variant: str | None = None, *, donor: str | None = None,
        reader: int = complete,
    ) -> None:
        if name in means:
            raise ValueError(("Duplicate arm", name))
        bill = {} if variant is None else dict(base)
        if reader:
            bill["reader"] = reader
        if variant is not None and variant in changes:
            bill["write"] = changes[variant]["matmul"]
        if donor is not None:
            if donor == variant:
                raise ValueError("A donor cannot be its recipient")
            bill["extra_icl"] = extra
            if donor in changes:
                bill["write"] = bill.get("write", 0) + changes[donor]["matmul"]
        means[name], bills[name] = estimate, bill

    p, s = state["proposed"]
    a1 = recipe.weight(s, read)
    put("proposed", recipe.combine(p, a1, read), "proposed")
    notes["weight"] = float(a1.mean())
    if not paired:
        return
    raw, sd = state["subset"]
    a0 = recipe.weight(sd, read)
    previous, old_sd = state["previous"]
    old, b1 = fuse(previous, old_sd, read)
    late, b0 = fuse(raw, sd, read)
    put("reader", read.refit)
    put("prior", read.scores[len(read.order):].cpu().numpy(), reader=partial)
    put("subset", raw, "subset", reader=0)
    put("write", p, "proposed", reader=partial)
    put("late", recipe.combine(raw, a0, read), "subset")
    put("matched", recipe.combine(raw, a1, read), "subset", donor="proposed")
    put("fixed", recipe.combine(p, a0, read), "proposed", donor="subset")
    # Old law and old direction. Also isolate each change without the other.
    put("previous", old, "previous")
    put("previous_write", previous, "previous", reader=partial)
    put("previous_late", late, "subset")
    put("previous_matched", recipe.combine(raw, b1, read), "subset", donor="previous")
    put("previous_current", recipe.combine(previous, recipe.weight(old_sd, read), read), "previous")
    put("previous_fixed", recipe.combine(previous, a0, read), "previous", donor="subset")
    put("new_old_fusion", fuse(p, s, read)[0], "proposed")
    put("new_old_fixed", recipe.combine(p, b0, read), "proposed", donor="subset")
    for label in ABLATIONS:
        alt, alt_sd = state[label]
        put(label, recipe.combine(alt, recipe.weight(alt_sd, read), read), label)
        put(label+"_write", alt, label, reader=partial)
        put(label+"_fixed", recipe.combine(alt, a0, read), label, donor="subset")
    if set(means) != set(ARMS):
        raise ValueError("Incomplete controls")
    # Reconstruct all shared-weight pairs again with the actual donor and recipient arrays.
    for alpha, off, on in ((a0, "late", "fixed"), (a1, "matched", "proposed"), (b0, "previous_late", "new_old_fixed")):
        if (not np.array_equal(means[off], recipe.combine(raw, alpha, read)) or
                not np.array_equal(means[on], recipe.combine(p, alpha, read))):
            raise ValueError(("Weight mismatch", off, on))
    notes.update(weight_raw=float(a0.mean()), weight_shift=float(np.abs(a1-a0).mean()),
                 sd_hash=digest(sd, s), alpha0=digest(a0), alpha1=digest(a1), beta0=digest(b0),
                 # Preserve the scalar arrays to allow exact recomputation at analysis time.
                 widths0=sd.tolist(), widths1=s.tolist())


@torch.no_grad()
def infer(
    engine: Frozen, table: Table, ids: np.ndarray, read: Evidence, count: int, *, paired: bool = False,
) -> Prediction:
    """Evaluate with one shared row encoder. Always return the individual arm costs."""
    if len(ids) != (len(table.y)+3)//4 or len(read.order) != len(ids):
        raise ValueError("Fixed quarter required")
    reliability = recipe.confidence(table.y[ids], read)
    names = ("proposed", "previous", *ABLATIONS) if paired else ("proposed",)
    costs = {label: Counter() for label in names}
    states, features, snapshots, scale = {}, [], [], []
    base = Counter()
    original = digest(ids, read.order, read.scores, read.refit, read.disagreement)
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        features.append(view.x.size(1))
        base.update(stages(ctx.bill))
        if paired:
            before = digest(view.x, view.y, ctx.active, ctx.hidden)
            states.setdefault("subset", []).append(ctx.statistics())
        for name in names:
            delta, counts = _message(ctx, read, reliability, name)
            costs[name].update(counts)
            states.setdefault(name, []).append(ctx.statistics(delta))
            if name == "proposed" and paired:
                k, h = len(ids), ctx.hidden.float()
                snapshots.append((before, digest(delta)))
                scale.append((float(delta[:, :k].norm()/h[:, :k].norm().clamp_min(1.e-8)),
                              float(delta[:, k:].norm()/h[:, k:].norm().clamp_min(1.e-8))))
            del delta
        if paired and digest(view.x, view.y, ctx.active, ctx.hidden) != before:
            raise ValueError("Mutated input to the matched comparison")
        del ctx
    if original != digest(ids, read.order, read.scores, read.refit, read.disagreement):
        raise ValueError("Changed ordered evidence")
    notes = dict(evidence=original, risk=read.risk, confidence=reliability, coefficients=read.weights,
                 reader=read.costs, writes={k: dict(v) for k, v in costs.items()}, trace=snapshots, scale=scale)
    means, bills = {}, {}
    state = {key: _endpoint(data) for key, data in states.items()}
    _record(means, bills, state, base, costs, read, notes, paired)
    pred = Prediction(ids, means, bills, features, notes)
    pred.validate(len(table.y), len(table.query), count)
    return pred


@torch.no_grad()
def predict_rars(
    x: pd.DataFrame,
    y: np.ndarray,
    query: pd.DataFrame,
    *,
    seed: int = 17,
    n_estimators: int = 1,
    engine: Frozen | None = None,
) -> np.ndarray:
    """Predict original-scale means for one continuous table.

    Parameters
    ----------
    x, y : pandas.DataFrame, numpy.ndarray
        Training rows and finite continuous labels.
    query : pandas.DataFrame
        Unlabeled rows with identical feature schema.
    seed : int
        Actual trial seed, as recorded in the per-draw ledger.
    n_estimators : int
        Number of views requested before the native width cap.
    engine : Frozen, optional
        Reuse a frozen checkpoint with no table-specific state.
    """
    table = Table(x, np.asarray(y, dtype=np.float64), query)
    ids = select_rows(table.y, (len(y)+3)//4, seed)
    read = evidence(table, ids, seed)
    pred = infer(engine or Frozen(), table, ids, read, n_estimators)
    return pred.means["proposed"]
