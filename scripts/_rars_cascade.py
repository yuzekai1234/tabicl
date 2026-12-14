"""Disentangle feedforward transport and signed attention matching in frozen TabICLv2.

Use only through the cascade and parity modes of study_rars_functional.py and
study_rars_reg_functional.py on A800 development panels. Off, old and neg are
the exact unmodified, positive and negative natural trajectories. Other arms
are causal probes. None of these costly parallel paths is used for prediction.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tabicl._model import attention

CASCADE = (
    "off", "old", "ff", "front", "ff1", "decoder", "take_ff", "block_ff", "take_front", "block_front",
    "take", "segment1", "segment2", "segment3", "initial", "late_only", "support", "query",
)
PARITY = (
    "off", "old", "neg", "pp", "mm", "pm", "mp", "p0", "0p", "m0", "0m", "zero", "mid", "even",
    "added", "removed", "mismatch", "wide_pp", "from_support", "from_query", "split0", "split1",
)
WIDE = {"zero", "mid", "even", "added", "removed", "mismatch", "wide_pp"}
SPLIT = {"from_support", "from_query", "split0", "split1"}
Pair = tuple[Tensor, Tensor]


# ---- Equal inner-product scale with two half-width terms
def products(name: str, down: Pair, up: Pair, neg: Pair) -> Pair:
    """Return the two concatenated projections before the original, unaltered attention scale."""
    if name not in WIDE:
        raise ValueError(name)
    q0, k0 = down
    qp, kp = up
    qm, km = neg
    cq, ck = .5*(qp.float()+qm.float()), .5*(kp.float()+km.float())
    dq, dk = .5*(qp.float()-qm.float()), .5*(kp.float()-km.float())
    if name in ("zero", "added", "removed"):
        cq, ck = q0, k0
    if name == "wide_pp":
        cq, ck = qp, kp
    if name in ("mid", "zero", "wide_pp"):
        dq = torch.zeros_like(dq)
        dk = torch.zeros_like(dk)
    if name in ("mismatch", "removed"):
        dk = -dk
    return torch.cat((cq, dq), -1).to(q0.dtype), torch.cat((ck, dk), -1).to(k0.dtype)


def _replay(
    name: str, banks: dict[str, Pair], v: Tensor, native: Callable, layer: int,
) -> Tensor:
    """Take actual scaled Q/K, keep the receiver's V, and do not materialize quadratic maps."""
    down, up = banks["off"], banks["old"]
    if name in WIDE:
        q, k = products(name, down, up, banks["neg"])
        d = v.size(-1)
        assert d == down[0].size(-1)
        return F.scaled_dot_product_attention(q, k, F.pad(v, (0, d)), scale=1./sqrt(d))[..., :d]
    if name in SPLIT:
        n = v.size(-2)
        qa, ka = up if name in ("from_support", "split1") else down
        qb, kb = up if name in ("from_query", "split1") else down
        p = native(qa[:, :, :n], ka, v, None, 0.)
        q = native(qb[:, :, n:], kb, v, None, 0.)
        return torch.cat((p, q), dim=-2)
    if name in ("pp", "mm", "pm", "mp", "p0", "0p", "m0", "0m"):
        pool = {"0": down, "p": up, "m": banks["neg"]}
        return native(pool[name[0]][0], pool[name[1]][1], v, None, 0.)
    if name in ("take_ff", "take_front"):
        pair = banks[name[5:]]
    elif name in ("block_ff", "block_front"):
        pair = down
    elif name.startswith("segment"):
        pair = up if layer//4 == int(name[-1])-1 else down
    elif name in ("take", "initial"):
        pair = up
    elif name == "late_only":
        pair = up if layer >= 4 else down
    else:
        raise ValueError(name)
    return native(*pair, v, None, 0.)


# ---- Direct D access in the FFN is independent of attention and identity access
def _step(
    block: nn.Module, x: Tensor, k: int, rope: nn.Module | None, name: str, layer: int, d: Tensor,
    banks: dict[str, Pair],
) -> Tensor:
    exposure = (name in ("ff", "block_ff") or name in ("front", "block_front") and layer < 4
                or name == "ff1" and layer == 0)
    donor = name in ("off", "old", "neg", "ff", "front")
    endogenous = donor or name in ("support", "query", "ff1") or name == "initial" and layer >= 4
    native = attention.bounded_sdpa
    calls = []

    def redirect(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        if (mask is not None or drop != 0. or q.shape[0] != 1 or key.shape[2] != k or q.shape[2] != x.shape[1]
                or q.size(-1) != v.size(-1)):
            raise ValueError("Unexpected native attention")
        calls.append(True)
        if donor:
            banks[name] = (q, key)
        if endogenous:
            return native(q, key, v, mask, drop)
        return _replay(name, banks, v, native, layer)

    with patch.object(attention, "bounded_sdpa", redirect):
        q = block.norm1(x)
        kv = q[:, :k]
        y = x + block._attn_block(q, kv, kv, rope=rope)
    if len(calls) != 1:
        raise ValueError("Expected a single native attention map")
    z = (y.float() + d).to(y.dtype) if exposure else y
    return y + block._ff_block(block.norm2(z))


@torch.no_grad()
def propagate(
    pred: nn.Module, off: Tensor, on: Tensor, negative: Tensor, k: int,
    finish: Callable[[Tensor], Tensor], mode: str,
) -> dict[str, Tensor]:
    """Recompute complete pathways in lockstep, using only the current layer's donor tensors."""
    names = {"cascade": CASCADE, "parity": PARITY}[mode]
    layers = pred.tf_icl.blocks
    if (pred.training or len(layers) != 12 or not 0 < k < off.size(1) or off.size(0) != 1
            or off.shape != on.shape or on.shape != negative.shape):
        raise ValueError("Expected a single frozen twelve-layer context")
    states = {name: off for name in names if name != "decoder"}
    states["old"] = on
    if mode == "parity":
        states["neg"] = negative
    else:
        states["support"] = torch.cat((on[:, :k], off[:, k:]), 1)
        states["query"] = torch.cat((off[:, :k], on[:, k:]), 1)
    d = on.float() - off.float()
    with attention.flash_attn3_toggle(False):
        for j, block in enumerate(layers):
            if not block.norm_first:
                raise ValueError("Pre-norm block required")
            banks = {}
            for name in states:
                states[name] = _step(block, states[name], k, pred.tf_icl.rope, name, j, d, banks)
            if mode == "cascade":
                if j == 0:
                    for a, b in zip(banks["ff"], banks["off"], strict=True):
                        if not torch.equal(a, b):
                            raise ValueError("First attention changed before FF access")
                if j < 4 and not torch.equal(states["ff"], states["front"]):
                    raise ValueError("Different front state")
            del banks
        if mode == "cascade":
            states["decoder"] = (states["off"].float() + d).to(off.dtype)
        return {a: finish(pred.decoder(pred.ln(h))) for a, h in states.items()}
