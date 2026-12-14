"""Local finite-sample corrections to the locked five-group conditional likelihood.

    bash scripts/run_rars_likelihood_trials.sh qlaw curvature first

This is a classifier development diagnostic. It uses the same folds and
measurement channels as the deployed likelihood. The Hessian dimension is
classes plus channels. All matrix products are bounded in the row dimension.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_evidence_transform import regularize
from _rars_matched import Setting, _design
from _rars_value_fit import MAX_CELLS, Measurements, Readout, _center, _derivatives, _newton, importance


# ---- Multinomial score curvature including the intercept coordinates
def variance(p: Tensor, centered: Tensor, cov: Tensor) -> Tensor:
    """Compute each conditional contrast's variance without materializing an n-by-c-by-c tensor."""
    c = p.size(1)
    a, b, d = cov[:c, :c], cov[:c, c:], cov[c:, c:]
    mean = p @ a
    intercept = a.diagonal() - 2.*mean + (p*mean).sum(1, keepdim=True)
    linear = b - (p @ b).unsqueeze(1)
    return intercept + ((2.*linear + centered @ d)*centered).sum(2)


def empirical(x: Tensor, labels: Tensor, weights: Tensor, bias: Tensor, beta: Tensor) -> Tensor:
    """Accumulate the outer products of individual unpenalized gradients."""
    c = len(bias)
    result = beta.new_zeros(len(beta), len(beta))
    batch = max(1, MAX_CELLS // (c*x.size(2)))
    for start in range(0, len(x), batch):
        rows = slice(start, start+batch)
        t = x[rows]
        p = (bias + beta[:c] + t @ beta[c:]).softmax(1)
        err = (p - F.one_hot(labels[rows], c)) * weights[rows, None]
        score = torch.cat((err, (t * err[:, :, None]).sum(1)), dim=1)
        result += score.T @ score
    return result


def adjusted(
    x: Tensor, weights: Tensor, bias: Tensor, beta: Tensor, covariances: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Return one half of the contraction of each covariance with the third derivative."""
    c = len(bias)
    out = {name: torch.zeros_like(beta) for name in covariances}
    batch = max(1, MAX_CELLS // (c*x.size(2)))
    for start in range(0, len(x), batch):
        rows = slice(start, start+batch)
        t = x[rows]
        p = (bias + beta[:c] + t @ beta[c:]).softmax(1)
        z = t-(t*p[:, :, None]).sum(1, keepdim=True)
        for name, cov in covariances.items():
            mass = .5 * weights[rows, None] * p * variance(p, z, cov)
            out[name][:c] += (mass-p*mass.sum(1, keepdim=True)).sum(0)
            out[name][c:] += z.flatten(0, 1).T @ mass.flatten()
    return out


def corrections(x: Tensor, y: Tensor, weights: Tensor, bias: Tensor, beta: Tensor, penalty: float) -> dict[str, Tensor]:
    """Use one regularized Hessian and compare two working assumptions for row heterogeneity."""
    c = len(bias)
    one = F.one_hot(y, c).float()
    _, h = _derivatives(x, one, weights, bias+beta[:c], beta[c:])
    h.diagonal().add_(penalty)
    inverse = torch.linalg.inv(h.double()).to(h.dtype)
    _, expected = _derivatives(x, one, weights.square(), bias+beta[:c], beta[c:])
    observed = empirical(x, y, weights, bias, beta)
    kernels = {"volume": inverse, "expected": inverse @ expected @ inverse,
               "observed": inverse @ observed @ inverse}
    kernels = {name: .5*(v+v.T) for name, v in kernels.items()}
    updates = adjusted(x, weights, bias, beta, kernels)
    output = {"check": beta}
    for name, term in updates.items():
        shift = inverse @ term
        output[name] = beta+shift
        output[name+"_reverse"] = beta-shift
        output[name+"_bias"] = torch.cat((beta[:c]+shift[:c], beta[c:]))
        output[name+"_slope"] = torch.cat((beta[:c], beta[c:]+shift[c:]))
    return output


# ---- Cross-fit exactly the same two receiver folds and the separate query forecast
def proposals(
    y: Tensor, u: Tensor, order: Tensor, measurements: list[Measurements],
) -> Iterator[tuple[str, Readout]]:
    """Adjust coefficients on the calibration part of each split, never on receivers."""
    active, omitted, whole = [regularize(g, "base_root") for g in measurements]
    k, c = len(y), active[0].size(1)
    counts = torch.bincount(u, minlength=c)
    size = len(active[0])
    first, second = order.tensor_split(2)
    widths = [a.size(2) for a in active]
    results: dict[str, Readout] = {}
    for fit, recv in ((first, second), (second, first), (order, slice(k, None))):
        target = y[fit]
        pop = counts + torch.bincount(target, minlength=c) * (k / len(fit))
        w = torch.cat((.5 * importance(target, pop), .5 * importance(u, pop)))
        w = w / w.mean()
        labels = torch.cat((target, u))
        design = [torch.cat((a[fit], b)) for a, b in zip(active, omitted, strict=True)]
        if isinstance(recv, slice):
            out = [.5 * (a[k:] + b) for a, b in zip(active, whole, strict=True)]
        else:
            out = [a[recv] for a in active]
        bias = (pop.float()+1.).log()
        bias -= bias.mean()
        x, dest = _design(design, out, bias, Setting())
        del design, out
        beta = _newton(x, labels, w, bias, 4.)
        fitted = corrections(x, labels, w, bias, beta, 4.)
        del x
        for name, coef in fitted.items():
            if name not in results:
                results[name] = Readout(dest.new_empty(size, c), dest.new_empty(size, c, len(active)))
            terms = torch.stack([g.sum(2) for g in (dest * coef[c:]).split(widths, 2)], 2)
            results[name].logits[recv] = _center(bias + coef[:c] + terms.sum(2))
            results[name].parts[recv] = terms
    yield from results.items()
