"""Conditional kernel balancing on the actual ICL keys of frozen RARS.

Use study_rars_key_measure.py or study_rars_reg_key_measure.py on A800.
This module has no query features or query outcomes in its weight estimator.
"""

from __future__ import annotations

from contextlib import contextmanager
from math import log, sqrt
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
import torch.nn.functional as F

from _rars_value_selection import _sketch
from study_rars_value import phase
from tabicl._model import attention


# ---- Fit the empirical mass of each selected key without changing class totals
MAIN = ("balanced", "early", "late_half")
MODES = ("old", "base_zero", "zero", "base_balanced", *MAIN, "shuffle", "reverse", "pooled")
NO_WRITE = ("off", "base_zero", "base_balanced")
FREQ = 64


def balance(d: Tensor) -> tuple[Tensor, Tensor]:
    """Compute dual log weights with a descent check and record primal and dual errors."""
    d = d.double()
    if d.ndim != 2 or not len(d) or not d.size(1):
        raise ValueError("Missing support")
    k = len(d)
    u = d.new_zeros(d.size(1))
    for _ in range(6):
        g = d @ u
        w = k*g.softmax(0)
        r = d.T @ w
        gradient = u+r
        if gradient.norm() < 1.e-10:
            break
        a = d-r/k
        hessian = a.T @ (a*w[:, None])
        hessian.diagonal().add_(1.)
        step = torch.linalg.solve_ex(hessian, gradient).result
        # log(k) cancels. Reuse the matrix-vector product for the backtracking path.
        old = .5*u.square().sum()+k*g.logsumexp(0)
        slope = .0001*(step*gradient).sum()
        path = d @ step
        rate = 1.
        for _ in range(16):
            candidate = u-rate*step
            loss = .5*candidate.square().sum()+k*(g-rate*path).logsumexp(0)
            if loss <= old-rate*slope:
                u = candidate
                break
            rate *= .5
        else:
            break
    logits = (d @ u).log_softmax(0)+log(k)
    w = logits.exp()
    r = d.T @ w
    before = d.sum(0).square().sum()
    after = r.square().sum()
    gap = (u+r).norm()
    entropy = (w*logits).sum()
    # The minimum primal can only improve upon unit mass. Fall back on a failed solve.
    valid = (after+2.*entropy <= before+1.e-9) & (w > 0.).all() & torch.isfinite(gap)
    if not valid:
        logits = torch.zeros_like(logits)
        w = torch.ones_like(w)
        after, entropy, gap = before, before*0., before.sqrt()
    stats = torch.stack((before, after, gap, entropy, w.square().sum(), w.min(), w.max(), (~valid).double()))
    return logits, stats


def grouped(features: Tensor, groups: Tensor, ids: Tensor) -> tuple[Tensor, dict]:
    """Fit a separate positive correction inside each represented stratum."""
    if (len(groups) != len(features) or groups.ndim != 1 or ids.ndim != 1 or ids.dtype != torch.long
            or len(ids.unique()) != len(ids) or not len(ids) or ids.min() < 0 or ids.max() >= len(features)):
        raise ValueError("Inconsistent grouping")
    keys = groups[ids]
    logw = features.new_empty(len(ids), dtype=torch.float64)
    audit, missing = [], 0
    for g in groups.unique():
        where = torch.where(keys == g)[0]
        if not len(where):
            missing += 1
            continue
        delta = features[ids[where]]-features[groups == g].mean(0)
        value, receipt = balance(delta)
        logw[where] = value
        audit.append(receipt)
        if (value.exp().sum()-len(where)).abs() > 1.e-7:
            raise ValueError("Incorrect total key mass")
    before, after, error, ent, norm, lo, hi, failures = torch.stack(audit).T
    return logw, dict(strata=len(audit), absent=missing, before=float(before.sum()), after=float(after.sum()),
                      error=float(error.max()), entropy=float(ent.sum()), ess=float(len(ids)/norm.sum()),
                      lo=float(lo.min()), hi=float(hi.max()), fallback=int(failures.sum()))


def weights(
    x: Tensor, labels: Tensor, ids: Tensor, seed: int, classification: bool, notes: dict,
) -> dict[str, Tensor]:
    """Return key biases and controlled alternatives in the original support order."""
    if x.ndim != 2 or len(labels) != len(x):
        raise ValueError("Missing training features or labels")
    record = {}
    with phase(record, "sketch"):
        z = _sketch(x.float(), seed)
        gen = torch.Generator(device=x.device).manual_seed(seed+411)
        angle = z @ torch.randn(z.size(1), FREQ, device=x.device, generator=gen)
        phi = torch.cat((angle.cos(), angle.sin()), 1).double()/sqrt(FREQ)
        if classification:
            strata = labels
        else:
            ranks = labels.argsort(stable=True).argsort(stable=True)
            strata = (ranks*8)//len(labels)
    with phase(record, "conditional"):
        value, audit = grouped(phi, strata, ids)
    with phase(record, "pooled"):
        pooled, marginal = grouped(phi, torch.zeros_like(strata), ids)
    notes.update(work=record, conditional=audit, pooled=marginal)
    shuffled = value.clone()
    for group in strata[ids].unique():
        where = torch.where(strata[ids] == group)[0]
        order = torch.randperm(len(where), generator=gen, device=x.device)
        shuffled[where] = value[where[order]]
    return dict(balanced=value, reverse=-value, pooled=pooled, shuffle=shuffled, zero=torch.zeros_like(value))


# ---- Structural intervention. Change only the already-scaled attention logits.
def _active(mode: str, layer: int) -> str:
    if mode == "early":
        return "balanced" if layer <= 6 else "zero"
    if mode == "late_half":
        return "zero" if layer <= 6 else "balanced"
    return mode.removeprefix("base_")


@contextmanager
def kernel(mode: str, logweights: dict[str, Tensor], receipt: dict) -> Iterator[None]:
    """Use a broadcast key mask and the same SDPA backend, including on zero controls."""
    if mode in ("off", "old"):
        yield
        return
    if mode not in MODES:
        raise ValueError("Unknown distribution intervention")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = attention.bounded_sdpa
    sizes = []
    k = len(logweights["balanced"])

    def intervene(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        if mask is not None or drop != 0. or key.size(-2) != k or q.size(0) != 1 or key.shape != v.shape:
            raise ValueError("Expected the complete, labeled training support only")
        which = _active(mode, len(sizes)+1)
        # Keep an aligned stride even if K is odd. The sliced mask contains exactly K entries.
        raw = logweights[which].to(q.dtype).reshape(1, 1, 1, k)
        bias = F.pad(raw, (0, (-k)%16))[..., :k]
        sizes.append(q.size(1)*q.size(-2)*k)
        if q.is_cuda:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return native(q, key, v, bias, 0.)
        return native(q, key, v, bias, 0.)

    with attention.flash_attn3_toggle(False), patch.object(attention, "bounded_sdpa", intervene):
        yield
    if len(sizes) != 12 or len(set(sizes)) != 1:
        raise ValueError("Incorrect number of ICL interactions")
    receipt[mode] = receipt.get(mode, 0)+sum(sizes)
