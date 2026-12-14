"""One query displacement matched to both calibration folds, evaluated on A800.

    bash scripts/run_rars_functional.sh qfoldmatch foldmatch first
    bash scripts/run_rars_unified.sh rfoldmatch1 4 4 1 study_rars_reg_functional.py --tag rfoldmatch1 --mode foldmatch

This is a training-only experiment. All arms have the exact same support
displacement, sequence of keys, and strong output evidence. No extra attention
layer or synthetic context token. Every query uses a shared operator determined by the supports.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_evidence_transform import regularize
from _rars_links import _fourier
from _rars_unified import EvidenceField, _inverse, _ridge
from _rars_frame_write import walsh
from _rars_value_fit import Measurements, Readout, estimate, importance


# ---- Query measurements from each pre-existing support calibrator
Pair = tuple[Tensor, Tensor]
BASE = ("old", "matched", "swapped", "pooled", "length", "average", "weighted", "read", "map")
CLASS_ONLY = ("omitted", "omitted_avg")
STATS = ("gamma", "mismatch", "objective", "exchange", "pooled", "norm", "spread", "delta", "support", "equation")


@dataclass
class Queries:
    """Calibrated coordinates in the two receiver folds, query rows only."""

    main: Pair
    omitted: Pair | None = None


def categorical(
    full: Tensor,
    y: Tensor,
    u: Tensor,
    score: Readout,
    field: EvidenceField,
    measurements: list[Measurements],
) -> Queries:
    """Verify both existing fold fits and apply them to new query measurement blocks."""
    k, c = len(y), score.logits.size(1)
    active, other, whole = [regularize(group, "base_root") for group in measurements]
    hist = torch.bincount(u, minlength=c)
    posterior = (score.logits - recipe.prior(full, y, c)).softmax(1)
    pi = torch.bincount(y, minlength=c).float()/k
    a, b = field.order.tensor_split(2)
    calibrated = []
    for train, group in ((b, a), (a, b)):
        target = y[train]
        pop = hist+torch.bincount(target, minlength=c)*(k/len(train))
        weight = torch.cat((.5*importance(target, pop), .5*importance(u, pop)))
        design = [torch.cat((v[train], t)) for v, t in zip(active, other, strict=True)]
        parts = []
        for ref, test in zip(active, whole, strict=True):
            query = ref[k:]
            parts.append(torch.cat((ref[group], .5*(query+test), query)))
        _, output = estimate(design, torch.cat((target, u)), pop, parts, 4., weight)
        support = output[:len(group)]
        torch.testing.assert_close(support, score.parts[group], rtol=1.e-5, atol=1.e-5)
        coords = (output-output.mean(1, keepdim=True)).flatten(1)
        scale = ((posterior[group]-pi).norm()/coords[:len(group)].norm().clamp_min(.001)).clamp_max(100.)
        torch.testing.assert_close(coords[:len(group)]*scale, field.scores[group], rtol=1.e-5, atol=1.e-5)
        main, omitted = (coords[len(group):]*scale).chunk(2)
        calibrated.append((main, omitted))
    return Queries((calibrated[0][0], calibrated[1][0]), (calibrated[0][1], calibrated[1][1]))


def continuous(
    mean: float, scale: float, field: EvidenceField, basis: Tensor, weights: Tensor,
) -> Queries:
    """Use only the out-of-fold convex coefficients, never a projection of the output refit."""
    k = len(field.order)
    if scale <= 0. or len(weights) != 3 or len(basis) != len(field.scores):
        raise ValueError("Invalid calibration")
    result = []
    for group, w in zip(field.order.tensor_split(2), weights[:2], strict=True):
        z = ((basis[group]@w-mean)/scale).float()
        torch.testing.assert_close(z, field.scores[group, 0], rtol=1.e-5, atol=1.e-5)
        x = ((basis[k:]@w-mean)/scale).float()
        result.append(torch.cat((x[:, None], recipe.KERNEL*_fourier(x)), 1))
    return Queries((result[0], result[1]))


# ---- Regularized inner product matching. Fit the operator once per view.
class _Balance:
    """Right multiply by the two regularized metric weights without an n by n attention map."""

    def __init__(self, support: Pair):
        a, b = support
        k = len(a)+len(b)
        d = a.size(1)
        if a.ndim != 2 or b.ndim != 2 or b.size(1) != d or min(len(a), len(b)) < 1:
            raise ValueError("Need two nonempty support folds")
        x = torch.cat(support).double()/sqrt(k)
        self.folds = x.split([len(a), len(b)])
        gram = x@x.T if k < d else x.T@x
        trace = gram.diagonal().sum()
        self.gamma = torch.where(trace > 0., gram.square().sum()/trace.clamp_min(1.e-100), torch.ones_like(trace))
        gram.diagonal().add_(self.gamma)
        dual = torch.linalg.solve(gram, x) if k < d else torch.linalg.solve(gram, x.T).T
        self.dual = dual.split([len(a), len(b)])
        # Use the small dimension to evaluate products of the form D S^T B.
        self.maps = tuple(s.T@b if len(s) >= d else None for s, b in zip(self.folds, self.dual, strict=True))
        self.moments = tuple(s.T@s if len(s) >= d else None for s in self.folds)

    def _multiply(self, x: Tensor, i: int, solve: bool) -> Tensor:
        weight = self.maps[i] if solve else self.moments[i]
        if weight is not None:
            return x@weight
        return (x@self.folds[i].T)@(self.dual if solve else self.folds)[i]

    def apply(self, original: Tensor, target: Pair) -> Tensor:
        """Return the unique optimum, rounded to the original model's update precision."""
        answer = original.double()
        for i, goal in enumerate(target):
            answer = answer+self._multiply(goal.double()-original.double(), i, True)
        return answer.to(original)

    def audit(self, original: Tensor, target: Pair, results: dict[str, Tensor]) -> Tensor:
        """Evaluate all losses against the SAME target, including the exchanged-fold control."""
        base = original.double()
        alpha = self.gamma
        right = torch.zeros_like(base)
        total = alpha.new_zeros(())
        for i, goal in enumerate(target):
            change = goal.double()-base
            piece = self._multiply(change, i, False)
            total = total+(piece*change).sum()
            right += piece
        obj, equation = [], alpha.new_zeros(())
        for name in ("matched", "swapped", "pooled"):
            change = results[name].double()-base
            lhs = self._multiply(change, 0, False)+self._multiply(change, 1, False)+alpha*change
            loss = total+((lhs-2.*right)*change).sum()
            obj.append(loss/total.clamp_min(1.e-90))
            if name == "matched":
                # Scale by the native displacement even when both calibrators agree up to roundoff.
                equation = (lhs-right).norm()/(right.norm()+alpha*base.norm()).clamp_min(1.e-60)
        norm = base.square().sum().clamp_min(1.e-90)
        stats = torch.stack((alpha, total, *obj, norm, (target[0].double()-target[1]).square().sum()/norm,
                             (results["matched"].double()-base).square().sum()/norm, alpha.new_zeros(()), equation))
        if (not torch.isfinite(stats).all() or equation > 1.e-5 or total < -1.e-12 or
                (total > 1.e-9*alpha*norm and (obj[0] > 1.000001 or obj[0] < -1.e-6
                                              or obj[0] > min(obj[1], obj[2])+1.e-6))):
            raise ValueError(("Invalid matched displacement", stats))
        return stats


# ---- The frozen REI map uses the same radius and frame for all three fits
def _coordinates(
    hidden: Tensor, field: EvidenceField, query: Queries, lam: float,
) -> tuple[tuple[Tensor, ...], Tensor]:
    t = field.scores.float()
    h, k = hidden.float(), len(field.order)
    radius = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
    x = h/radius
    frame = walsh(t.size(1), x.size(1), h.device, recipe.SEED)
    scale = recipe.STEP*field.confidence*radius
    received = torch.empty_like(h)
    predictions = []
    for i, ref in enumerate((*field.order.tensor_split(2), slice(k))):
        center, offset = x[ref].mean(0), t[ref].mean(0)
        slope = _ridge(x[ref]-center, t[ref]-offset)
        inverse = _inverse(slope, frame, lam)
        expected = (x[k:]-center)@slope
        if i < 2:
            residual = t[ref]-offset-(x[ref]-center)@slope
            received[ref] = (residual@inverse)*scale
            tests = [query.main[i], t[k:]]
            if query.omitted is not None:
                tests.append(query.omitted[i])
        else:
            received[k:] = ((t[k:]-offset-expected)@inverse)*scale
            tests = [query.main[0], query.main[1]]
        predictions.extend(((item.float()-offset-expected)@inverse)*scale for item in tests)
    return tuple(predictions), received


@torch.no_grad()
def candidates(
    hidden: Tensor, field: EvidenceField, query: Queries, lam: float, record: list[Tensor],
) -> list[tuple[str, Tensor]]:
    """Compute controls and verify the support shift against an independent replay."""
    k = len(field.order)
    if (hidden.ndim != 2 or len(hidden) != len(field.scores) or lam <= 0. or
            not torch.equal(field.order.sort().values, torch.arange(k, device=hidden.device))):
        raise ValueError("Inconsistent order or field")
    if any(a.shape != field.scores[k:].shape or a.device != hidden.device
           for a in (*query.main, *(query.omitted or ()))):
        raise ValueError("Different query layout")
    with torch.autocast(hidden.device.type, enabled=False):
        original = recipe.update(hidden, field, lam=lam)
        outputs, check = _coordinates(hidden, field, query, lam)
        if not torch.equal(check, original):
            raise ValueError("Reconstructed state changed")
        a, b = field.order.tensor_split(2)
        balance = _Balance((original[a], original[b]))
        q = original[k:]
        j = 3 if query.omitted is not None else 2
        first, second = targets = outputs[0], outputs[j]
        avg = (first+second)*.5
        match = balance.apply(q, targets)
        norm = match.norm(dim=1, keepdim=True)
        length = torch.where(norm > 0., match*(q.norm(dim=1, keepdim=True)/norm.clamp_min(1.e-30)), q)
        values = dict(old=q, matched=match, swapped=balance.apply(q, (second, first)),
                      pooled=balance.apply(q, (avg, avg)), length=length, average=avg,
                      weighted=(first*len(a)+second*len(b))/k,
                      read=(outputs[-2]+outputs[-1])*.5, map=(outputs[1]+outputs[j+1])*.5)
        if query.omitted is not None:
            other = outputs[2], outputs[j+2]
            values.update(omitted=balance.apply(q, other), omitted_avg=.5*(other[0]+other[1]))
        stats = balance.audit(q, targets, values)
        results = [(name, torch.cat((original[:k], value), 0)) for name, value in values.items()]
        stats[8] = torch.stack([(v[:k]-original[:k]).abs().amax() for _, v in results]).amax()
        if tuple(values) != BASE+(CLASS_ONLY if query.omitted is not None else ()) or stats[8] != 0.:
            raise ValueError("Changed support position or missing comparison")
        record.append(stats.cpu())
        return results
