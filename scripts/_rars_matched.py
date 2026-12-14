"""A retrospective likelihood for cross-fitted classification evidence, development only.

Used via study_rars_matched.py. Given two rows and their unordered pair
of training labels, compare the observed assignment against its exchange.
This adds no classifier. It conditions out intercepts and class frequencies.
Neither reference labels from a receiving half nor validation outcomes are
used. The receiving folds and outputs are unchanged across comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_evidence_transform import regularize
from _rars_value_fit import MAX_CELLS, Measurements, Readout, _center, _derivatives, importance


# ---- Assignment likelihood with bounded work for frequent classes
@dataclass(frozen=True)
class Setting:
    """One preassigned contrast in the training-only likelihood experiment."""

    rank: float = 0.
    pair: str = "natural"
    target_power: float = 1.
    center: bool = False
    scale: str = "raw"
    share: float | None = .5


def settings() -> dict[str, Setting]:
    """All use one set of slopes for every class and every source population."""
    return {
        "check": Setting(),
        "pair": Setting(.5),
        "strong": Setting(.8),
        "within": Setting(.5, "within"),
        "cross": Setting(.5, "cross"),
        "equal": Setting(.5, "equal"),
        "root": Setting(target_power=.5),
        "balanced": Setting(target_power=0.),
        "natural": Setting(share=None),
        "natural_pair": Setting(.5, share=None),
        "center": Setting(center=True),
        "unit": Setting(center=True, scale="unit"),
        "impact": Setting(center=True, scale="contrast"),
        "impact_pair": Setting(.5, center=True, scale="contrast"),
    }


def exchange_design(
    x: Tensor, y: Tensor, w: Tensor, border: int, mode: str, repeats: int = 2,
) -> tuple[Tensor, Tensor]:
    """Sample uniform quantiles of the other-label training mass, never the receiver."""
    if not 0 < border < len(x):
        raise ValueError("Missing source")
    device = x.device
    own = torch.arange(len(x), device=device)
    c = x.size(1)
    if mode == "equal":
        mass = w.new_zeros(c).scatter_add_(0, y, w)
        w = w / mass[y].clamp_min(1.e-12)
    gen = torch.Generator(device=device).manual_seed(4783)
    # Permute within label to avoid dependence on the order of the training data.
    permutation = torch.randperm(len(x), generator=gen, device=device)
    ids, paired, weights = [], [], []
    blocks = [(own, own)]
    if mode in ("within", "cross"):
        a, b = own[:border], own[border:]
        blocks = [(a, a), (b, b)] if mode == "within" else [(a, b), (b, a)]
    for src, dst in blocks:
        assigned = permutation if mode not in ("within", "cross") else dst[torch.randperm(
            len(dst), generator=gen, device=device)]
        sorted_rows = assigned[torch.argsort(y[assigned], stable=True)]
        prefix = w[sorted_rows].double().cumsum(0)
        offset = torch.searchsorted(y[sorted_rows], y[src])
        stop = torch.searchsorted(y[sorted_rows], y[src], right=True)
        prefix0 = F.pad(prefix, (1, 0))
        before, after = prefix0[offset], prefix0[stop]
        usable = before + (prefix[-1] - after)
        frac = torch.rand(len(src), repeats, device=device, generator=gen, dtype=torch.float64)
        frac = (frac + torch.arange(repeats, device=device)) / repeats
        z = usable[:, None] * frac
        z = torch.where(z >= before[:, None], z + (after-before)[:, None], z)
        index = torch.searchsorted(prefix, z, right=True).clamp_max_(len(prefix)-1)
        row = src.repeat_interleave(repeats)
        other = sorted_rows[index.flatten()]
        ids.append(row)
        paired.append(other)
        weights.append(w[row]*(y[row] != y[other]))
    i, j = torch.cat(ids), torch.cat(paired)
    value = (x[i, y[i]] - x[i, y[j]]) + (x[j, y[j]] - x[j, y[i]])
    mass = torch.cat(weights)
    return value, mass * (.5 * len(x) / mass.sum().clamp_min(.01))


def _rank_grad(pairs: Tensor, mass: Tensor, slopes: Tensor) -> tuple[Tensor, Tensor]:
    prob = (pairs @ slopes).sigmoid()
    return pairs.T @ ((prob-1.) * mass), pairs.T @ (pairs * (mass * prob * (1.-prob))[:, None])


# ---- Convex composite with a single intercept and coefficient vector
def solve(x: Tensor, y: Tensor, w: Tensor, bias: Tensor, border: int, config: Setting) -> Tensor:
    """Minimize ordinary and conditional assignment loss plus a common ridge prior."""
    c = len(bias)
    truth = F.one_hot(y, c).to(x)
    w = w / w.mean()
    if config.rank > 0.:
        z, v = exchange_design(x, y, w, border, config.pair)
        v = v * config.rank
        w = w * (1.-config.rank)
    coef = x.new_zeros(c + x.size(2))
    grid = x.new_tensor([1., .5, .25, .125, 0.])
    weighted = truth * w[:, None]
    batch = max(1, MAX_CELLS // (c * len(grid)))
    for _ in range(6):
        grad, hess = _derivatives(x, truth, w, bias + coef[:c], coef[c:])
        if config.rank > 0.:
            g, h = _rank_grad(z, v, coef[c:])
            grad[c:] += g
            hess[c:, c:] += h
        hess.diagonal().add_(4.)
        step = torch.linalg.solve_ex(hess, grad + 4.*coef).result
        options = coef[:, None] - step[:, None] * grid
        loss = 2. * options.square().sum(0)
        for start in range(0, len(y), batch):
            rows = slice(start, start+batch)
            scores = bias[:, None] + options[:c] + x[rows] @ options[c:]
            loss -= (weighted[rows, :, None] * scores.log_softmax(1)).sum((0, 1))
        if config.rank > 0.:
            loss += v @ F.softplus(-(z @ options[c:]))
        coef = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return coef


def _design(
    design: Measurements, test: Measurements, prior: Tensor, config: Setting,
) -> tuple[Tensor, Tensor]:
    widths = [a.size(2) for a in design]
    non_tree = torch.cat(design[:-1], 2)
    columns = torch.cat([prior.new_full((d,), d**.5) for d in widths[:-1]])
    scale = non_tree.var(0).mean(0).sqrt().clamp_min(.1)*columns
    mean = non_tree.mean(0)
    if not config.center:
        x = torch.cat(((non_tree-mean)/scale, design[-1]-prior[:, None]), 2)
        dest = torch.cat(((torch.cat(test[:-1], 2)-mean)/scale, test[-1]-prior[:, None]), 2)
        return x, dest
    x = torch.cat(design, 2)
    x = x - x.mean(1, keepdim=True)
    dest = torch.cat(test, 2)
    dest = dest - dest.mean(1, keepdim=True)
    if config.scale != "raw":
        relevant = x.var(0).mean(0).sqrt().clamp_min(.1)
        if config.scale == "contrast":
            scale = relevant[:-widths[-1]] * columns
        tree = relevant[-widths[-1]:]
    else:
        tree = prior.new_ones(widths[-1])
    center = x.mean(0)
    d = torch.cat((scale, tree))
    return (x-center)/d, (dest-center)/d


def calibrate(
    y: Tensor, u: Tensor, order: Tensor, measurements: list[Measurements], config: Setting,
) -> Readout:
    """Change the objective on the same observations, without using receiver outcomes."""
    active, omitted, whole = [regularize(g, "base_root") for g in measurements]
    k, c = len(y), active[0].size(1)
    counts = torch.bincount(u, minlength=c)
    size = len(active[0])
    first, second = order.tensor_split(2)
    out = Readout(active[0].new_empty(size, c), active[0].new_empty(size, c, len(active)))
    widths = [a.size(2) for a in active]
    for fit, recv in ((first, second), (second, first), (order, slice(k, None))):
        yfit = y[fit]
        pop = counts + torch.bincount(yfit, minlength=c) * (k/len(fit))
        adjusted = pop if config.target_power == 1. else (pop+1.).pow(config.target_power)
        share = config.share if config.share is not None else len(fit) / (len(fit)+len(u))
        w = torch.cat((share * importance(yfit, adjusted), (1.-share) * importance(u, adjusted)))
        design = [torch.cat((a[fit], b)) for a, b in zip(active, omitted, strict=True)]
        if isinstance(recv, slice):
            output = [.5 * (a[k:] + n) for a, n in zip(active, whole, strict=True)]
        else:
            output = [a[recv] for a in active]
        bias = (pop.float()+1.).log()
        bias -= bias.mean()
        x, dest = _design(design, output, bias, config)
        coef = solve(x, torch.cat((yfit, u)), w, bias*config.target_power, len(fit), config)
        terms = torch.stack([g.sum(2) for g in (dest * coef[c:]).split(widths, 2)], 2)
        out.logits[recv] = _center(bias + coef[:c] + terms.sum(2))
        out.parts[recv] = terms
    return out
