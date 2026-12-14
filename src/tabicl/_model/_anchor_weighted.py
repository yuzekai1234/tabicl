"""Attention over runs of genuinely identical labeled training records.

Softmax assigns a group of m identical keys total probability proportional
to exp(score + log(m)). Source-length scaling must still see the expanded
number of keys. Row-independent updates, including the support-only column
summaries, thus agree by induction in exact arithmetic. This applies after
the full preprocessing pass. Unlabeled requests are always separate.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._anchor_equality import _fingerprint
from .kv_cache import KVCacheEntry
from .layers import MultiheadAttention
from .tabicl import TabICL


# ---- Collapse only contiguous, verified (x, y) ties
@dataclass
class LabeledRuns:
    """Original row IDs, multiplicities and inverse indices for exact compression."""

    ids: Tensor
    counts: Tensor
    inverse: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, x: Tensor, y: Tensor, seed: int = 42) -> LabeledRuns:
        """Keep a separate run when the same features carry different labels."""
        if (x.ndim != 2 or min(x.shape) < 1 or y.shape != (len(x),)
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError("Expected a nonempty finite preprocessed support table")
        gen = torch.Generator(device=x.device).manual_seed(seed)
        coef = torch.randint(1, 2**62, (x.size(1),), device=x.device, generator=gen, dtype=torch.long) | 1
        key = _fingerprint(x, coef)
        group = y.argsort(stable=True)
        order = group[key[group].argsort(stable=True)]
        values, labels = x[order], y[order]
        same = (values[1:] == values[:-1]).all(1) & (labels[1:] == labels[:-1])
        begin = F.pad(~same, (1, 0), value=True)
        bounds = torch.nonzero(begin).flatten()
        lengths = F.pad(bounds, (0, 1), value=len(x)).diff()
        ids, perm = order[bounds].sort()
        inverse = torch.empty_like(order)
        inverse[order] = perm.argsort()[begin.cumsum(0) - 1]
        return cls(ids, lengths[perm], inverse)


# ---- Read-only, single-view module wrappers
def _replace(block: nn.Module, **children: nn.Module) -> nn.Module:
    """Copy only the module edges. No new backbone parameters or in-place edits."""
    out = copy(block)
    if not children.keys() <= block._modules.keys():
        raise TypeError("Expected an ordinary nested attention module")
    out._modules = {**block._modules, **children}
    return out


class _AtLength(nn.Module):
    def __init__(self, op: nn.Module, length: int):
        super().__init__()
        self.op = op
        self.length = length
        self.training = False

    def forward(self, q: Tensor, n: int) -> Tensor:
        return self.op(q, self.length)


class _MassAttention(nn.Module):
    def __init__(self, attention: MultiheadAttention, bias: Tensor, n: int | None):
        super().__init__()
        self.op = attention
        if n is not None and attention.ssmax_layer is not None:
            self.op = _replace(attention, ssmax_layer=_AtLength(attention.ssmax_layer, n))
        self.register_buffer("bias", bias, persistent=False)
        self.training = False

    def forward(self, q: Tensor, k: Tensor | None, v: Tensor | None, **kwargs):
        if any(kwargs.get(name) is not None for name in ("key_padding_mask", "attn_mask", "rope")):
            raise ValueError("Mass keys require unmasked, position-free attention")
        # A float mask can disable fused attention, materializing H*Q*K scores.
        # Lift the same log mass into one extra coordinate after SSMax. Use
        # explicit scaling, zero the other channels, and keep the KV format.
        op = self.op
        *batch, n, d = q.shape
        heads = op.num_heads
        width = d // heads
        extra = 8 - width % 8

        def split(t: Tensor) -> Tensor:
            return t.view(*batch, -1, heads, width).transpose(-3, -2)

        cache: KVCacheEntry | None = kwargs.get("cached_kv")
        if cache is None:
            qp, kp, vp = F._in_projection_packed(q, k, v, op.in_proj_weight, op.in_proj_bias)
            key, value = split(kp), split(vp)
        else:
            b = op.in_proj_bias
            qp = F.linear(q, op.in_proj_weight[:d], None if b is None else b[:d])
            key, value = cache.key, cache.value
        if key.size(-2) != self.bias.numel():
            raise ValueError("One mass is required per real key")
        qh = split(qp).reshape(-1, heads, n, width)
        if op.ssmax_layer is not None:
            qh = op.ssmax_layer(qh, key.size(-2))
        qh = F.pad(qh, (0, extra))
        kh = F.pad(key.reshape(-1, heads, key.size(-2), width), (0, extra))
        vh = F.pad(value.reshape_as(kh[..., :width]), (0, extra))
        qh[..., width] = width**.5
        kh[..., width] = self.bias
        out = F.scaled_dot_product_attention(qh, kh, vh, scale=width**-.5)
        merged = out[..., :width].transpose(-3, -2).reshape(*batch, n, d)
        result = op.out_proj(merged)
        return (result, key, value) if cache is None and kwargs.get("need_kv") else result


def weighted_view(
    model: TabICL, counts: Tensor, length: int | None, columns: bool = True, deep: bool = True,
) -> TabICL:
    """Build a parameter-sharing evaluation view for one fitted support multiset.

    Parameters
    ----------
    model : TabICL
        Already fitted evaluation backbone. Do not move, train or save the view.
    counts : Tensor
        One positive mass per real active key. For lossless use these are
        labeled run lengths, with length equal to the number of original rows.
    length : int or None
        Source-length input to all adjusted SSMax modules. None leaves the
        compressed length in place for an ablation.
    columns, deep : bool
        Select the support-to-inducing and ICL attention paths respectively.
    """
    if (model.training or counts.ndim != 1 or not len(counts) or not torch.isfinite(counts).all()
            or (counts <= 0).any() or (length is not None and length < 1)):
        raise ValueError("Expected positive key weights and a frozen model")
    bias = counts.float().log()

    def adjust(block: nn.Module) -> nn.Module:
        return _replace(block, attn=_MassAttention(block.attn, bias, length))

    changed = {}
    if columns:
        col = model.col_embedder
        blocks = nn.ModuleList([
            _replace(b, multihead_attn1=adjust(b.multihead_attn1)) for b in col.tf_col.blocks
        ])
        blocks.training = False
        changed["col_embedder"] = _replace(col, tf_col=_replace(col.tf_col, blocks=blocks))
    if deep:
        head = model.icl_predictor
        blocks = nn.ModuleList([adjust(b) for b in head.tf_icl.blocks])
        blocks.training = False
        changed["icl_predictor"] = _replace(head, tf_icl=_replace(head.tf_icl, blocks=blocks))
    return _replace(model, **changed)
