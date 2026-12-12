"""Factor a pre-ICL perturbation into its four uses in the first block.

Run study_selective_write_paths.py. In an ordinary pre-norm block the input
feeds residual addition, query projection, key projection and value
projection. A binary intervention changes each of these four independently,
with no new deep rows or second branch after the first block. All later
operations use the block's actual output.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from tabicl._model._selective import read_context


FACTORS = ("residual", "query", "key", "value")
RULES = tuple(f"p{i:02d}" for i in range(16)) + ("unpackedoff", "unpackedon", "after1", "after4", "after8", "after11")


# ---- No mixed K/V projection may silently become two different attention calls
@contextmanager
def _mixed(first, clean: Tensor, changed: Tensor, k: int, mask: int, split: bool) -> Iterator[None]:
    if (clean.ndim != 3 or clean.shape != changed.shape or clean.size(0) != 1
            or not 0 < k < clean.size(1) or not 0 <= mask < 16):
        raise ValueError("Expected one real sequence and a valid intervention")
    entered = []

    def inject(module, arguments):
        q0, k0, v0 = arguments
        if entered or q0.shape != clean.shape or k0.shape != clean[:, :k].shape or k0.shape != v0.shape:
            raise ValueError("Use one ordinary ICL layer call")
        entered.append(True)
        # Only the opposite state needs a second norm. The other path has
        # already been normalized by this exact block, including affine terms.
        stored = changed if not mask & 1 else clean
        other = first.norm1(stored) if first.norm_first else stored
        q = other if bool(mask & 2) != bool(mask & 1) else q0
        alternate = other[:, :k]
        key = alternate if bool(mask & 4) != bool(mask & 1) else k0
        value = alternate if bool(mask & 8) != bool(mask & 1) else v0
        return q, key, value.clone() if split else value

    handle = first.attn.register_forward_pre_hook(inject)
    try:
        yield
        if not entered:
            raise ValueError("Missing first attention")
    finally:
        handle.remove()


@torch.no_grad()
def _predict(
    predictor, support: Tensor, query: Tensor, classes: int, delta: Tensor, rule: str,
) -> Tensor:
    """Operate after native support labels have been added, before attention."""
    if rule not in RULES or predictor.training:
        raise ValueError("Unknown path or training mode")
    k = support.size(1)
    clean = torch.cat((support, query), 1)
    if delta.shape != clean.shape:
        raise ValueError("Missing row perturbations")
    layers = predictor.tf_icl.blocks
    if rule.startswith("after"):
        i = int(rule[5:])
        if not 0 < i < len(layers):
            raise ValueError("The requested delayed injection has no receiver")
        called = []

        def delay(module, args, kwargs):
            if called:
                raise ValueError("Repeated neural pass")
            called.append(True)

            def add(x: Tensor) -> Tensor:
                return (x.float() + delta).to(x.dtype)

            if args:
                return (add(args[0]), *args[1:]), kwargs
            return args, dict(kwargs, q=add(kwargs["q"]))

        handle = layers[i].register_forward_pre_hook(delay, with_kwargs=True)
        try:
            result = read_context(predictor, support, query, classes)
            if not called:
                raise ValueError("No delayed receiver")
            return result
        finally:
            handle.remove()
    # Cast each operand as in the native code, before their concatenation.
    changed = torch.cat(((support.float() + delta[:, :k]).to(support.dtype),
                         (query.float() + delta[:, k:]).to(query.dtype)), 1)
    mask = {"unpackedoff": 0, "unpackedon": 15}.get(rule)
    split = mask is not None
    if not split:
        mask = int(rule[1:])
    x = changed if mask & 1 else clean
    if mask in (0, 15) and not split:
        return read_context(predictor, x[:, :k], x[:, k:], classes)
    with _mixed(layers[0], clean, changed, k, mask, split):
        return read_context(predictor, x[:, :k], x[:, k:], classes)


# ---- Exact marginal effects averaged over all 4! entry orders
def _effects(values: np.ndarray) -> np.ndarray:
    """Return an additive allocation, in the same metric units as the inputs."""
    if values.shape[-1] != 16 or not np.isfinite(values).all():
        raise ValueError("All sixteen configurations must be finite")
    out = np.zeros((*values.shape[:-1], 4), dtype=float)
    for i in range(4):
        bit = 1 << i
        for mask in range(16):
            if not mask & bit:
                out[..., i] += (values[..., mask | bit] - values[..., mask]) / (4 * math.comb(3, mask.bit_count()))
    if not np.allclose(out.sum(-1), values[..., -1] - values[..., 0], atol=1.e-9):
        raise ValueError("The four paths do not reconstruct the observed contrast")
    return out


def _summary(data: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for suffix in ("shift", "dual"):
        for metric in ("d_auc", "d_logloss"):
            keys = ["dataset", "profile"]
            matrix = data.pivot(index=keys, columns="strategy", values=metric)
            cols = ["sample_" + rule + suffix for rule in RULES]
            raw = matrix[cols].to_numpy()
            values = pd.DataFrame(_effects(raw[:, :16]), index=matrix.index, columns=FACTORS)
            values["total"] = raw[:, 15] - raw[:, 0]
            values["off_difference"] = raw[:, 16] - raw[:, 0]
            values["on_difference"] = raw[:, 17] - raw[:, 15]
            for i, rule in enumerate(RULES[18:], 18):
                values[rule] = raw[:, i] - raw[:, 0]
            parts.append(values.reset_index().assign(metric=metric, decoder=suffix))
    return pd.concat(parts, ignore_index=True)
