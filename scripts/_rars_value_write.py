"""Render a conditional likelihood in the frozen first ICL block's value coordinates.

Use through study_rars_value.py. No training row is materialized here. On/off
share the same context, output score, class code, prior and joint decoder.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_flop_context import Context, Table


# ---- Identifiable real rows and common class code
def encoded(views: list[tuple], labels: Tensor, c: int) -> list[tuple]:
    """Two injective, balanced ten-way coordinates for 11 to 100 classes."""
    if c <= 10:
        return views
    if len(views) != 2 or c > 100:
        raise ValueError("Two native coordinates must cover the complete vocabulary")
    code = np.random.default_rng(42).permutation(c)
    digits = (code % 10, (code % 10 + code // 10) % 10)
    if len(np.unique(np.stack(digits, 1), axis=0)) != c:
        raise ValueError("Repeated code")
    result = []
    for j, d in enumerate(digits):
        t = copy(views[j][0])
        key = np.random.default_rng(42 + j).permutation(10)[d]
        mapping = torch.as_tensor(key, device=labels.device, dtype=torch.long)
        t.y = mapping[labels].to(t.y.dtype)
        t.c = 10
        result.append((t, mapping))
    return result


def prior(population: Tensor, active: Tensor, c: int) -> Tensor:
    """Return the same centered log prevalence correction for both arms."""
    a = torch.bincount(population.long(), minlength=c)
    b = torch.bincount(active.long(), minlength=c)
    w = ((a + 1.) / (b + 1.)).log()
    return w - w.mean()


@dataclass
class Head:
    """A fixed preprocessing view and an immutable native context shared across controls."""

    table: Table
    mapping: Tensor
    ctx: Context
    raw: Tensor

    def project(self, p: Tensor) -> Tensor:
        """Marginalize probabilities in the original joint vocabulary."""
        return p.new_zeros(len(p), self.table.c).index_add_(1, self.mapping, p)

    def dictionary(self) -> Tensor:
        """Value projection of the mean active representation under each counterfactual label."""
        pred = self.table.model.icl_predictor
        block = pred.tf_icl.blocks[0]
        attn = block.attn
        mu = self.ctx.hidden[0, :self.ctx.k].float().mean(0)
        labels = torch.arange(self.table.c, device=mu.device)[None].float()
        tokens = mu + pred.y_encoder(labels)[0].float()
        value = F.linear(block.norm1(tokens), attn.in_proj_weight.chunk(3)[2].float())
        result = F.linear(value, attn.out_proj.weight.float())
        return result - result.mean(0)


def open_heads(views: list[tuple], ids: Tensor) -> list[Head]:
    """Prepare once and verify the unmodified ICL path."""
    out = []
    for t, mapping in views:
        ctx = Context(t, ids)
        raw = ctx.evaluate()
        if raw.k != len(ids) or raw.logits.shape != (len(t.query), t.c):
            raise ValueError("Native context mismatch")
        out.append(Head(t, mapping, ctx, raw.logits))
    return out


# ---- Two components, normalized only on real support recipients
def _scale(value: Tensor, ref: Tensor, order: Tensor) -> Tensor:
    out = torch.empty_like(value)
    for block in order.tensor_split(2):
        s = (ref[block].norm() / value[block].norm().clamp_min(.001)).clamp_max(100.)
        out[block] = value[block] * s
    k = len(order)
    s = (ref[:k].norm() / value[:k].norm().clamp_min(.001)).clamp_max(100.)
    out[k:] = value[k:] * s
    return out


def _contrast(z: Tensor, basis: Tensor) -> Tensor:
    """Tag signed component contrasts by deterministic Walsh signs."""
    d, groups = basis.size(1), z.size(2)
    index = torch.arange(d, device=basis.device)
    masks = []
    for j in range(groups):
        code = index & j
        sign = torch.ones_like(index)
        for _ in range(groups.bit_length()):
            sign = sign * (1. - 2. * (code % 2))
            code = code // 2
        masks.append(sign)
    keys = torch.stack(masks)[:, None, :] * basis
    return torch.einsum("ncg,gcd->nd", z, keys)


def components(
    head: Head,
    target: Tensor,
    prob: Tensor,
    parts: Tensor,
    order: Tensor,
) -> tuple[Tensor, Tensor]:
    """Map both the pooled score and its zero-sum decomposition to a frozen representation."""
    width, label = head.table.c, head.mapping
    g = head.project(prob)
    # Differentiate log sum exp over each digit in joint logit space.
    weight = prob / g[:, label].clamp_min(1.e-9)
    m = parts.new_zeros(len(parts), width, parts.size(2))
    m.index_add_(1, label, parts * weight[..., None])
    m = m - m.mean(1, keepdim=True)
    pi = F.one_hot(label[target], width).float().mean(0)
    base = head.dictionary()
    ref = (g - pi) @ base
    lifted = (g.clamp_min(.0001).log() - pi.clamp_min(.0001).log()) @ base
    residual = _contrast(m - m.mean(-1, keepdim=True), base)
    return _scale(lifted, ref, order), _scale(residual, ref, order)


def controls(mean: Tensor, residual: Tensor, order: Tensor) -> dict[str, Tensor]:
    """Break a coordinate convention or the correspondence to real rows, leaving all scores fixed."""
    mixed = mean + residual
    gen = torch.Generator(device=mean.device).manual_seed(257)
    perm = torch.arange(len(mean), device=mean.device)
    for fold in order.tensor_split(2):
        perm[fold] = fold[torch.randperm(len(fold), device=mean.device, generator=gen)]
    rotation = torch.randperm(mean.size(1), device=mean.device, generator=gen)
    return dict(common=mean, factor=residual, shuffled=mixed[perm], rotation=mixed[:, rotation], reverse=-mixed)


# ---- Common late decoder
def decode(heads: list[Head], logits: list[Tensor], base: Tensor, weight: float) -> Tensor:
    """Combine the same shallow score with native marginal predictions, with twelve fixed updates."""
    n = len(heads)
    if n == 1:
        return logits[0][:, heads[0].mapping].lerp(base, weight)
    q = base.log_softmax(1)
    native = [s.log_softmax(1) for s in logits]
    for _ in range(12):
        current = q.softmax(1)
        error = sum((s - h.project(current).clamp_min(1.e-15).log())[:, h.mapping] for h, s in zip(heads, native))
        q = (q + (weight * (base - q) + (1. - weight) * error) / (weight + n * (1. - weight))).log_softmax(1)
    return q
