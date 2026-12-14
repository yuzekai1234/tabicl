"""One mirror descent step on the label moment of a frozen attention head.

    bash scripts/run_rars_functional.sh qmirror mirror first
    bash scripts/run_rars_unified.sh rmirror1 4 4 1 study_rars_reg_functional.py --tag rmirror1 --mode mirror

Training-only intervention. The second SDPA in one block is a real extra
expense. Only the original value coordinates leave the attention sublayer.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from _rars_links import _fourier
from tabicl._model import attention


# ---- One intervention per pass. Layers are numbered starting at one.
PLANS = {
    "base_pad": (6, "pad"), "base_label": (6, "label"),
    "pad": (6, "pad"), "label": (6, "label"), "reverse": (6, "reverse"), "uniform": (6, "uniform"),
    "support": (6, "support"), "query": (6, "query"),
    "field_pad": (6, "field_pad"), "field": (6, "field"),
    "early_pad": (2, "pad"), "early": (2, "label"),
    "late_pad": (11, "pad"), "late": (11, "label"),
}
PAIRS = {
    "base_label": "base_pad", "label": "pad", "reverse": "pad", "uniform": "pad",
    "support": "pad", "query": "pad", "field": "field_pad", "early": "early_pad", "late": "late_pad",
}
COLUMNS = ("rows", "head", "extra", "before", "after", "increases", "above_1e_minus5", "max_increase", "value_rms")


def categorical(labels: Tensor, probability: Tensor) -> tuple[Tensor, Tensor]:
    """Use the original vocabulary, even for coded heads."""
    return F.one_hot(labels.long(), probability.size(1)).float(), probability.float()


def continuous(labels: Tensor, scores: Tensor) -> tuple[Tensor, Tensor]:
    """Lift standardized labels and out-of-fold scores to the same unit sphere."""
    return _fourier(labels.flatten().float()), _fourier(scores[:, 0].float())


# ---- Explicit scaling keeps the original temperature after padding for the moment slots
def augmented(
    q: Tensor, k: Tensor, v: Tensor, marker: Tensor, query_shift: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply a factored logit change and return the unaltered content and new moment."""
    d, m = q.size(-1), marker.size(-1)
    pad = (-m) % 8
    if (q.ndim != 4 or len(q) != 1 or k.shape != v.shape or q.shape[:2] != k.shape[:2]
            or k.size(-1) != d or marker.shape != (k.size(-2), m)
            or query_shift.shape != (*q.shape[:-1], m) or m < 1):
        raise ValueError("Inconsistent moment or native attention dimensions")
    extra = F.pad(marker.to(k), (0, pad)).expand(1, k.size(1), -1, -1)
    queries = torch.cat((q, F.pad((sqrt(d)*query_shift).to(q), (0, pad))), dim=-1)
    keys = torch.cat((k, extra), dim=-1)
    values = torch.cat((v, extra.to(v)), dim=-1)
    y = F.scaled_dot_product_attention(queries, keys, values, scale=1./sqrt(d))
    return y[..., :d], y[..., d:d+m]


def _trace(
    split: int, before: Tensor, after: Tensor, moment: Tensor, adjusted: Tensor, target: Tensor,
) -> Tensor:
    old = .5*(target-moment.float()).square().sum(-1)[0]
    new = .5*(target-adjusted.float()).square().sum(-1)[0]
    rms = (after.float()-before.float()).square().mean(-1)[0]
    values = []
    for rows in (slice(split), slice(split, None)):
        a, b = old[:, rows], new[:, rows]
        change = b-a
        extra = ((moment.size(-1)+7)//8)*8
        common = torch.ones_like(change[:, 0])
        values.append(torch.stack((common*a.size(1), common*before.size(-1), common*extra,
                                   a.mean(-1), b.mean(-1), (change > 0.).float().mean(-1),
                                   (change > 1.e-5).float().mean(-1), change.amax(-1).clamp_min(0.),
                                   rms[:, rows].mean(-1).sqrt()), dim=-1))
    return torch.stack(values, dim=1)


def step(
    q: Tensor, k: Tensor, v: Tensor, labels: Tensor, target: Tensor, mode: str,
) -> tuple[Tensor, Tensor]:
    """Measure the incoming label distribution under this same head, then tilt it once."""
    if mode not in {kind for _, kind in PLANS.values()} or len(target) != q.size(-2) or len(labels) != k.size(-2):
        raise ValueError("Invalid mirror treatment")
    n = len(labels)
    marker = target[:n] if mode in ("field", "field_pad") else labels
    zero = target.new_zeros((*q.shape[:-1], target.size(1)))
    raw, mu = augmented(q, k, v, marker, zero)
    if mode in ("pad", "field_pad"):
        shifted, shifted_mu = raw, mu
    else:
        residual = target[None, None] - mu.to(target)
        if mode == "uniform":
            residual = (target-marker.mean(0)).expand_as(mu)
        elif mode == "reverse":
            residual = -residual
        elif mode == "support":
            residual[..., n:, :] = 0.
        elif mode == "query":
            residual[..., :n, :] = 0.
        shifted, shifted_mu = augmented(q, k, v, marker, residual)
    return shifted, _trace(n, raw, shifted, mu, shifted_mu, target)


# ---- Use the exact pre-normalization and decoder of the frozen trajectory
@torch.no_grad()
def run(
    pred: nn.Module, off: Tensor, on: Tensor, labels: Tensor, target: Tensor, finish: Callable[[Tensor], Tensor],
) -> tuple[dict[str, Tensor], Tensor]:
    """Replay two natural inputs and the fixed diagnostics without retaining full attention matrices."""
    k = len(labels)
    encoder = pred.tf_icl
    if (pred.training or len(encoder.blocks) != 12 or off.shape != on.shape or len(off) != 1
            or not 0 < k < off.size(1) or len(target) != off.size(1)
            or labels.ndim != 2 or labels.size(1) != target.size(1)):
        raise ValueError("Expected a frozen v2 model with paired support and query coordinates")
    for value in (labels, target):
        if not torch.isfinite(value).all() or value.float().norm(dim=1).amax() > 1.00001:
            raise ValueError("Moment coordinates must be in the unit ball")
    outputs, traces = {}, []
    with attention.flash_attn3_toggle(False):
        for name in ("off", "old", *PLANS):
            state = off if name == "off" or name.startswith("base_") else on
            layer, action = PLANS.get(name, (0, ""))
            calls = []

            def intervene(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
                if mask is not None or drop != 0.:
                    raise ValueError("Expected unmasked frozen attention")
                with torch.autocast(q.device.type, enabled=False):
                    value, trace = step(q, key, v, labels, target, action)
                calls.append(trace)
                return value

            for idx, block in enumerate(encoder.blocks, start=1):
                if idx == layer:
                    with patch.object(attention, "bounded_sdpa", intervene):
                        state = block(q=state, train_size=k, rope=encoder.rope)
                else:
                    state = block(q=state, train_size=k, rope=encoder.rope)
            if len(calls) != int(layer > 0):
                raise ValueError("Wrong number of attention interventions")
            traces.extend(calls)
            outputs[name] = finish(pred.decoder(pred.ln(state)))
    if not torch.equal(outputs["pad"], outputs["field_pad"]):
        raise ValueError("Same-width zero interventions should be identical")
    return outputs, torch.stack(traces)
