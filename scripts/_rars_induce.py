"""A low-dimensional exponential moment for the first column inducing vectors.

    bash scripts/run_rars_lab.sh moment1 4 induce --panel half1 --evidence hbank1 --source jac1.GNCELBR --args cut1.CEA

The omitted data only enter scalar class-conditional moment calculations in
group-width plus C dimensions. This reconstructs the FIRST support-to-inducer
summary in real arithmetic. The K support tokens alone go through the native
column residual stream, every other ISAB, the row blocks and full ICL.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_gain import compare
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import new_view
from _rars_tangent_kernel import simple


# ---- Compile the frozen input and label projections to a low-dimensional statistic
def _dictionary(col, classes: int, length: int) -> tuple:
    layer = col.tf_col.blocks[0]
    block = layer.multihead_attn1
    if not block.norm_first or col.affine:
        raise ValueError("Expected pre-norm nonaffine TabICLv2")
    attn = block.attn
    model = col.in_linear
    labels = col.y_encoder(torch.arange(classes, device=model.weight.device).float()[None])[0]
    heads = attn.num_heads
    width = model.out_features // heads
    # The intercept appears once per token, absorbed by the one-hot class term.
    base = torch.cat((model.weight.T, labels+model.bias))
    base -= base.mean(1, keepdim=True)
    gram = (base @ base.T)/base.shape[1]
    basis = base * block.norm1.weight
    wq, wk, wv = attn.in_proj_weight.chunk(3, 0)
    bq, _, bv = attn.in_proj_bias.chunk(3)
    key, value = [(basis @ w.T).reshape(len(base), heads, width).transpose(0, 1) for w in (wk, wv)]
    shift = bv if block.norm1.bias is None else bv + wv @ block.norm1.bias
    q = F.linear(block.norm1(layer.ind_vectors), wq, bq).view(-1, heads, width).transpose(0, 1)
    if attn.ssmax_layer is not None:
        q = attn.ssmax_layer(q[None], length)[0]
    score = (q @ key.transpose(1, 2))/width**.5
    return gram, block.norm1.eps, score, value, shift


def _summary(tile: Tensor, y: Tensor, classes: int, col, coeff: tuple, bias: Tensor | None) -> Tensor:
    gram, eps, score, value, shift = coeff
    layer = col.tf_col.blocks[0]
    block = layer.multihead_attn1
    # Coordinates only. Do not materialize per-row model-width K/V or a column token for U.
    h = F.one_hot(y.long(), classes).float()[None].expand(len(tile), -1, -1)
    z = torch.cat((tile, h), -1)
    z = z * ((z @ gram * z).sum(-1, keepdim=True)+eps).clamp_min(eps).rsqrt()
    score = score.flatten(0, 1)
    result = score @ z.transpose(-1, -2)
    if bias is not None:
        result += bias
    alpha = result.softmax(-1) @ z
    alpha = alpha.view(len(z), len(value), -1, value.size(1))
    update = (alpha @ value).transpose(1, 2).flatten(2) + shift
    out = block.attn.out_proj(update) + layer.ind_vectors
    return out + block._ff_block(block.norm2(out))


def compute(col, x: Tensor, y: Tensor, classes: int, length: int, bias: Tensor | None = None) -> Tensor:
    """Collect exponential moments and return only the inducing summaries."""
    groups = col.feature_grouping(x[None])[0].transpose(0, 1).float()
    params = _dictionary(col, classes, length)
    tile = max(1, (1 << 25)//(params[2].size(0)*params[2].size(1)*len(x)))
    summaries = [_summary(part, y, classes, col, params, bias) for part in groups.split(tile)]
    return torch.cat(summaries)[None]


# ---- Replace just one summary in the development-only encoder
@contextmanager
def replace(col, summaries: Tensor) -> Iterator[None]:
    """Preserve native computation and precision everywhere except one sufficient statistic."""
    offset = 0
    def forward(query: Tensor, k: Tensor, v: Tensor) -> Tensor:
        nonlocal offset
        n = query.size(1)
        out = summaries[:, offset:offset+n]
        offset += n
        if out.shape != query.shape:
            raise ValueError("Column mismatch")
        return out
    with patch.object(col.tf_col.blocks[0].multihead_attn1, "forward", forward):
        yield
    if offset != summaries.size(1):
        raise ValueError("Missing columns")


def variants(col, x: Tensor, ids: Tensor, v: View) -> dict:
    """Separate changes of effective length, class composition, and omitted moments."""
    k, y, c = len(ids), v.y.long(), v.c
    shift = prior(y, ids, c)
    base = compute(col, x[ids], y[ids], c, k)
    full = compute(col, x, y, c, len(x))
    matched = compute(col, x, y, c, k, -shift[y])
    return dict(base=base, size=compute(col, x[ids], y[ids], c, len(x)), moment=full, balanced=matched,
                prior=compute(col, x[ids], y[ids], c, len(x), shift[y[ids]]), half=base.lerp(full, .5))


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Only K genuine examples enter row feature interactions and ICL across all arms."""
    ids, y, x = data["ids"], data["labels"], data["x"]
    inputs_x = torch.cat((x[ids], data["query"]))
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    shift = prior(y, ids, z.size(1))
    col = model.col_embedder
    scores, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        scores["common"] += v.forward(simple(v, y[ids], z, t, shift))[:, v.mapping]
        for key, write in variants(col, x, ids, v).items():
            with replace(col, write):
                new = new_view(model, v, inputs_x, v.mapping, ids, y)
            scores[key] += new.forward()[:, v.mapping]
            scores[key + "_both"] += new.forward(simple(new, y[ids], z, t, shift))[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: s for key, s in out.items() if key.split("/")[0] in ("only", "fit", "mid")}
