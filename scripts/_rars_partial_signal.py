"""A partial ridge prediction as a shared candidate residual for frozen RARS.

    bash scripts/run_rars_functional.sh qpart partial first
    bash scripts/run_rars_unified.sh rpart1 4 4 1 study_rars_reg_functional.py --tag rpart1 --mode partial

Only training-panel identifiers are allowed by the drivers. See
docs/rars_partial_signal_protocol.md for the fitted reference populations.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP, update
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Center all three arrays relative to the same training fold before calling
@dataclass(frozen=True)
class Partial:
    """Normal-equation coefficients of the baseline and conditional predictor."""

    link: Tensor
    native: Tensor
    signal: Tensor
    gram: Tensor
    cross: Tensor
    rho: Tensor
    tau: Tensor

    def solve(self, tau: Tensor) -> Tensor:
        """Use the same training moments with another evidence penalty."""
        return _solve(self.gram, self.cross, tau)


def _solve(gram: Tensor, rhs: Tensor, ridge: Tensor) -> Tensor:
    matrix = .5*(gram+gram.T)
    matrix.diagonal().add_(ridge.clamp_min(1.e-7))
    return torch.linalg.solve_ex(matrix, rhs).result


def partial(x: Tensor, t: Tensor, y: Tensor) -> Partial:
    """Measure what a ridge predictor gains from observing a second feature set.

    Use the Gram of both residuals and penalized coefficients to construct
    the Schur complement without subtraction of nearly equal large matrices.
    """
    if not (x.ndim == t.ndim == y.ndim == 2 and len(x) == len(y) == len(t) and len(x)):
        raise ValueError("Require a shared nonempty reference group")
    d, m = x.size(1), t.size(1)
    rho = (x.square().sum()/d).clamp_min(1.e-7)
    p, native = _ridge(x, torch.cat((t, y), 1)).split((m, y.size(1)), 1)
    r, e = t-x@p, y-x@native
    gram = r.T@r + rho*(p.T@p)
    rhs = r.T@e + rho*(p.T@native)
    tau = gram.diagonal().mean().clamp_min(1.e-7)
    return Partial(p, native, _solve(gram, rhs, tau), gram, rhs, rho, tau)


def _norm_match(value: Tensor, like: Tensor) -> Tensor:
    size = value.norm(dim=1, keepdim=True)
    scaled = value*(like.norm(dim=1, keepdim=True)/size.clamp_min(1.e-10))
    return torch.where(size > 1.e-10, scaled, torch.zeros_like(value))


def _fold(
    x: Tensor, t: Tensor, y: Tensor, dest: Tensor, evidence: Tensor, lam: float,
) -> Iterator[tuple[str, Tensor]]:
    """Estimate all readouts from x, t, y. No access to the receiver labels."""
    x0, t0 = x.mean(0), t.mean(0)
    x, t, y, dest, evidence = x-x0, t-t0, y-y.mean(0), dest-x0, evidence-t0
    m, d = y.size(1), x.size(1)
    wt, wy = (walsh(z, d, x.device, SEED).to(x) for z in (t.size(1), m))
    law = partial(x, t, y)
    r = evidence-dest@law.link
    h = _inverse(law.native, wy, lam)
    by_label = (r@law.signal)@h
    yield "reference", r@_inverse(law.link, wt, lam)
    yield "label", by_label
    yield "bridge", (r@law.signal)@_inverse(law.link@law.signal, wy, lam)
    yield "frame", (r@law.signal)@wy/sqrt(lam)
    yield "sample", (r@law.solve(law.gram.diagonal().sum()/sqrt(len(x))))@h
    total = t.square().sum()/t.size(1)
    yield "total", (r@law.solve(total))@h
    yield "uncorrected", (evidence@_solve(t.T@t, t.T@y, total))@h
    # Permutation acts only on the positive-control label array of the fitting fold.
    gen = torch.Generator(device=x.device).manual_seed(1013)
    perm = torch.randperm(len(x), device=x.device, generator=gen)
    fake = partial(x, t, y[perm])
    yield "shuffle", (r@fake.signal)@_inverse(fake.native, wy, lam)


# ---- All candidates use the same support identities, scores and final readout
@torch.no_grad()
def candidates(
    hidden: Tensor,
    field: EvidenceField,
    targets: Tensor,
    references: list[Tensor],
    lam: float,
) -> Iterator[tuple[str, Tensor]]:
    """Compute the augmentation on held-out supports and then on independent queries.

    Each of the three reference matrices must be scored by the calibrator
    of its recipient, not by the ordinary out-of-fold calibrator of the
    reference. Otherwise a receiving label can reach its own supervision.
    """
    k = len(field.order)
    if len(references) != 3 or targets.ndim != 2 or len(targets) != k or len(hidden) != len(field.scores):
        raise ValueError("Invalid fold structure")
    first, second = field.order.tensor_split(2)
    folds = [(second, first), (first, second), (field.order, slice(k, None))]
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        original = update(hidden, field, lam=lam)
        radius = hidden[:k].float().norm().clamp_min(1.e-6)/sqrt(k)
        x = hidden.float()/radius
        output = {}
        for (ref, dst), train in zip(folds, references, strict=True):
            if train.shape != (len(ref), field.scores.size(1)):
                raise ValueError("Reference dimension mismatch")
            for key, value in _fold(x[ref], train.float(), targets[ref].float(),
                                    x[dst], field.scores[dst].float(), lam):
                if key not in output:
                    output[key] = torch.empty_like(x)
                output[key][dst] = value*(STEP*field.confidence*radius)
    yield "old", original
    for key, result in output.items():
        yield key, result
        if key in ("reference", "label", "bridge", "shuffle"):
            yield key+"_equal", _norm_match(result, original)
    yield "blend", .5*(original+output["label"])
    yield "blend_equal", .5*(original+_norm_match(output["label"], original))
