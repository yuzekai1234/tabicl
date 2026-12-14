"""Local score correction, shared by the two frozen prediction tasks.

Used only on the development panels by study_rars_{,reg_}local_calibration.py.
The calibration reference and recipients are separate before any normalization.
"""

from __future__ import annotations

from math import sqrt

import torch
from torch import Tensor

from _rars_value_fit import Readout

MAIN = ("joint", "location", "detail")
MODES = ("old", *MAIN, "fixed", "shuffle")
WIDTH = 64


# ---- Construct a low-rank kernel solely from the calibration features
def _scale(z: Tensor, n: int) -> Tensor:
    z = z - z[:n].mean(0)
    return z / z[:n].square().sum(1).mean().sqrt().clamp_min(1.e-12)


def features(location: Tensor, detail: Tensor, n: int, mode: str) -> Tensor:
    """Project locations and/or disagreements onto bounded radial features."""
    if (mode not in MODES[1:] or not 1 <= n < len(location) or len(location) != len(detail)
            or location.ndim != 2 or detail.ndim != 2):
        raise ValueError("Expected compatible reference and receiver features")
    parts = []
    if mode != "detail":
        parts.append(_scale(location.double(), n))
    if mode != "location":
        parts.append(_scale(detail.double(), n))
    x = torch.cat(parts, 1) / sqrt(len(parts))
    rng = torch.Generator(device=x.device).manual_seed(9149)
    centers = x[torch.randperm(n, device=x.device, generator=rng)[:WIDTH]]
    dist = x.square().sum(1, True) + centers.square().sum(1) - 2.*(x @ centers.T)
    phi = torch.exp(-.5 * dist.clamp_min(0.))
    return _scale(phi, n)


def solve(
    phi: Tensor,
    error: Tensor,
    curvature: Tensor,
    weight: Tensor,
    mode: str,
) -> tuple[Tensor, dict]:
    """Estimate one nonnegative variance and one coefficient per response coordinate."""
    n, c = error.shape
    if (mode not in MODES[1:] or len(phi) <= n or curvature.shape != error.shape or weight.shape != (n,)
            or weight.min() < 0 or weight.sum() <= 0 or curvature.min() < 0):
        raise ValueError("Invalid reference equations")
    x, query = phi[:n].double(), phi[n:].double()
    if mode == "shuffle":
        rng = torch.Generator(device=x.device).manual_seed(4307)
        x = x[torch.randperm(n, device=x.device, generator=rng)]
    a = weight.double()/weight.double().mean()
    v = curvature.double()
    g = (error.double()*a[:, None]).T @ x
    b = ((a.square()*x.square().sum(1))*v.sum(1)).sum()
    width = x.size(1)
    info = x.new_zeros(c, width, width)
    tile = max(1, 2**21//(c*width))
    for start in range(0, n, tile):
        sl = slice(start, start+tile)
        h = v[sl]*a[sl, None]
        part = x[sl, None, :]*h[:, :, None]
        info += (x[sl].T @ part.flatten(1)).view(width, c, width).transpose(0, 1)
    g2, i2 = g.square().sum(), info.square().sum()
    share = ((g2-b)/i2.clamp_min(1.e-20)).clamp(0., 1.) if mode != "fixed" else g2.new_ones(())
    gram = info*share
    gram.diagonal(dim1=1, dim2=2).add_(1.)
    solution = torch.linalg.solve_ex(gram, (share*g).unsqueeze(2)).result.squeeze(2)
    result = query @ solution.T
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite correction")
    return result, dict(nfit=n, width=width, classes=c, share=float(share), g2=float(g2), noise=float(b),
                        i2=float(i2), norm=float(solution.norm()))


# ---- Keep the original group dimension, joint class vocabulary and target scales
def _terms(x: Readout) -> tuple[Tensor, Tensor]:
    p = x.logits.softmax(1)
    parts = x.parts - x.parts.mean(1, keepdim=True)
    z = parts - parts.mean(2, keepdim=True)
    return p, z.flatten(1)


def categorical(
    fit: Readout, labels: Tensor, weight: Tensor, receive: Readout, mode: str,
) -> tuple[Readout, dict]:
    """Estimate an additive centered logit correction without changing contrasts between groups."""
    n, c = fit.logits.shape
    p, z = _terms(fit)
    q, u = _terms(receive)
    x = features(torch.cat((p, q)), torch.cat((z, u)), n, mode)
    error = torch.nn.functional.one_hot(labels, c).double() - p.double()
    values, note = solve(x, error, p.double()*(1.-p.double()), weight, mode)
    shift = ((values-values.mean(1, True))*(1.-1./c)).to(receive.logits)
    note["rms"] = float(shift.square().mean().sqrt())
    return Readout(receive.logits+shift, receive.parts+shift[:, :, None]/receive.parts.size(2)), note


def continuous(
    fit: Tensor,
    y: Tensor,
    w: Tensor,
    receive: Tensor,
    mode: str,
) -> tuple[Tensor, dict]:
    """Use identical support-fit units for the omitted-only and full query measurements."""
    n = len(y)
    if len(fit) != n or w.ndim != 1 or fit.size(1) != len(w) or w.min() < 0:
        raise ValueError("Inconsistent real-valued observations")
    v = torch.cat((fit, receive)).double()
    mu = v @ w.double()
    detail = (v-mu[:, None])*w.double().sqrt()
    phi = features(mu[:, None], detail, n, mode)
    error = y.double() - mu[:n]
    unit = error.square().mean().sqrt()
    residual = (error/unit.clamp_min(1.e-20))[:, None]
    value, note = solve(phi, residual, torch.ones_like(residual), torch.ones_like(y), mode)
    shift = value[:, 0]*unit
    note["rms"] = float(shift.square().mean().sqrt())
    return shift, note
