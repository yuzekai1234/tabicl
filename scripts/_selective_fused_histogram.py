"""Experimental support-only histogram split for the residual-tree reader.

The reference in _anchor_boost.py materializes a gradient per row, channel
and candidate, followed by both child tensors. Here integer gradients are
accumulated into one histogram. A second kernel scans thresholds and reduces
the gain inside each (feature, node). Used by study_selective_fused_histogram.py.
No change to the library backend or precision on the neural path.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tabicl._model import _anchor_graph
from tabicl._model._anchor_boost import _UNITS


# ---- Histograms, stable within the 32-bit sample limit
@triton.jit(do_not_specialize=["sample", "nodes", "features"])
def _histogram_kernel(
    X, leaf, terms, out, sample, nodes, features,
    BINS: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    block, feature, channel = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = block * BLOCK + tl.arange(0, BLOCK)
    ok = row < sample
    node = tl.load(leaf + row, ok, other=0).to(tl.int32)
    key = tl.load(X + feature * sample + row, ok, other=0).to(tl.int32)
    value = tl.load(terms + channel * sample + row, ok, other=0.)
    value = libdevice.rint(value * SCALE).to(tl.int32)
    offset = ((channel * nodes + node) * features + feature) * BINS + key
    ok = ok & (node >= 0) & (node < nodes) & (key >= 0) & (key < BINS)
    tl.atomic_add(out + offset, value, mask=ok, sem="relaxed")


@triton.jit(do_not_specialize=["pairs"])
def _gain_kernel(
    hist, score, split, pairs, ridge, C: tl.constexpr, BINS: tl.constexpr, SCALE: tl.constexpr,
):
    pair = tl.program_id(0)
    index = tl.arange(0, BINS)
    left = tl.full((BINS,), 0., tl.float32)
    right = tl.full((BINS,), 0., tl.float32)
    # On this A800 PyTorch reduces a short outer dimension into four
    # interleaved partial sums. The order matters for near-tied thresholds.
    left1, left2, left3 = left, left, left
    right1, right2, right3 = right, right, right
    for c in tl.static_range(C):
        g = tl.load(hist + (c * pairs + pair) * BINS + index)
        h = tl.load(hist + ((C + c) * pairs + pair) * BINS + index)
        gl = tl.cumsum(g, axis=0).to(tl.float32) / SCALE
        hl = tl.cumsum(h, axis=0).to(tl.float32) / SCALE
        gr = tl.sum(g, axis=0).to(tl.float32) / SCALE - gl
        hr = tl.sum(h, axis=0).to(tl.float32) / SCALE - hl
        pos = tl.div_rn(gl * gl, tl.maximum(hl, 0.) + ridge)
        neg = tl.div_rn(gr * gr, tl.maximum(hr, 0.) + ridge)
        if c % 4 == 0:
            left += pos
            right += neg
        elif c % 4 == 1:
            left1 += pos
            right1 += neg
        elif c % 4 == 2:
            left2 += pos
            right2 += neg
        else:
            left3 += pos
            right3 += neg
    left = ((left + left1) + left2) + left3
    right = ((right + right1) + right2) + right3
    total = tl.where(index < BINS - 1, left + right, -float("inf"))
    value, arg = tl.max(total, 0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(score + pair, value)
    tl.store(split + pair, arg)


@triton.jit(do_not_specialize=["count", "features", "nodes"])
def _advance_kernel(X, leaf, axis, bound, out, count, features, nodes, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < count
    node = tl.load(leaf + row, valid, other=0).to(tl.int32)
    valid = valid & (node >= 0) & (node < nodes)
    feature = tl.load(axis + node, valid, other=0).to(tl.int32)
    threshold = tl.load(bound + node, valid, other=0)
    valid = valid & (feature >= 0) & (feature < features)
    value = tl.load(X + row * features + feature, valid, other=0)
    tl.store(out + row, node * 2 + (value > threshold).to(tl.int32), mask=valid)


# ---- API of one tree step, under the existing fitting limits
def _histograms(digits: Tensor, address: Tensor, residual: Tensor, nodes: int, bins: int) -> Tensor:
    features, sample = digits.shape
    channels = residual.size(0)
    if (not digits.is_cuda or not 0 < sample < 32768 or residual.shape[1:] != (sample,)
            or residual.dtype != torch.float32 or channels % 2 or bins not in (32, 64, 128)
            or address.shape != (sample,) or nodes < 1 or channels * features * nodes * bins > 2**28):
        raise ValueError("Expected a bounded fixed-point CUDA histogram")
    target = torch.zeros((channels, nodes, features, bins), dtype=torch.int32, device=digits.device)
    _histogram_kernel[(triton.cdiv(sample, 256), features, channels)](
        digits.contiguous(), address.contiguous(), residual.contiguous(), target,
        sample, nodes, features, bins, _UNITS, 256, num_warps=4,
    )
    return target


def _split(
    digits: Tensor, address: Tensor, residual: Tensor, nodes: int, bins: int,
    ridge: float, stable: bool = False,
) -> tuple[Tensor, Tensor]:
    if not stable or ridge <= 0:
        raise ValueError("Only the stable fixed-point tree is supported")
    counts = _histograms(digits, address, residual, nodes, bins)
    channels, _, d, _ = counts.shape
    scores = residual.new_empty((nodes, d))
    position = torch.empty_like(scores, dtype=torch.long)
    _gain_kernel[(nodes * d,)](
        counts, scores, position, nodes * d, ridge, channels // 2, bins, _UNITS,
        num_warps=1, enable_fp_fusion=False,
    )
    axis = scores.argmax(1)
    return axis, position.gather(1, axis[:, None]).flatten()


def _advance(z: Tensor, leaf: Tensor, column: Tensor, threshold: Tensor, rows: Tensor) -> Tensor:
    # fit_graph always passes arange(n) and contiguous original digits.
    if (not z.is_contiguous() or len(rows) != len(z) or len(leaf) != len(z)
            or len(column) != len(threshold)):
        raise ValueError("Expected one contiguous digit row per example")
    result = torch.zeros_like(leaf)
    _advance_kernel[(triton.cdiv(len(z), 256),)](
        z, leaf, column, threshold, result, len(z), z.size(1), len(column), 256,
    )
    return result


@contextmanager
def histogram_backend(enabled: bool) -> Iterator[None]:
    """Swap just two hot functions in an isolated, single-worker experiment."""
    if not enabled:
        yield
        return
    with patch.object(_anchor_graph, "_split", _split), patch.object(_anchor_graph, "_step", _advance):
        yield
