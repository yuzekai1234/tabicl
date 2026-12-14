"""Prototype fused fixed-point histogram primitives for CUDA research runs.

These kernels are optional. Import them only on the test server with
Triton installed. The reference and fused fits use the same fixed-point
scale, row samples, bins and stopping depths.
"""

from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl

from tabicl._model._anchor_boost import _fixed


# ---- Only integer atomics touch a shared bucket
@triton.jit
def _histogram(
    digits, address, stats, hist,
    sample, stride,
    BINS: tl.constexpr, CHANNELS: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr,
):
    col = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < sample
    channel = tl.arange(0, PAD)
    leaf = tl.load(address + row, mask=valid, other=0).to(tl.int32)
    digit = tl.load(digits + col * sample + row, mask=valid, other=0).to(tl.int32)
    cells = col * stride + leaf * BINS + digit
    mask = valid[:, None] & (channel[None, :] < CHANNELS)
    value = tl.load(stats + channel[None, :] * sample + row[:, None], mask=mask, other=0)
    tl.atomic_add(hist + cells[:, None] * CHANNELS + channel[None, :], value, mask=mask, sem="relaxed")


@triton.jit
def _best(
    hist, out, threshold, ridge,
    BINS: tl.constexpr, CLASSES: tl.constexpr,
):
    ix = tl.program_id(0)
    test = tl.arange(0, BINS)
    start = (ix * BINS + test) * (2 * CLASSES)
    left = tl.full((BINS,), 0., tl.float32)
    right = tl.full((BINS,), 0., tl.float32)
    for cls in tl.static_range(CLASSES):
        g = tl.load(hist + start + cls)
        h = tl.load(hist + start + CLASSES + cls)
        gl = tl.cumsum(g, 0).to(tl.float32) * (1. / 65536.)
        hl = tl.cumsum(h, 0).to(tl.float32) * (1. / 65536.)
        gr = tl.sum(g, 0).to(tl.float32) * (1. / 65536.) - gl
        hr = tl.sum(h, 0).to(tl.float32) * (1. / 65536.) - hl
        left += tl.div_rn(gl * gl, hl + ridge)
        right += tl.div_rn(gr * gr, tl.maximum(hr, 0.) + ridge)
    gain = tl.where(test < BINS - 1, left + right, -float("inf"))
    tl.store(out + ix, tl.max(gain, 0))
    tl.store(threshold + ix, tl.argmax(gain, 0, tie_break_left=True))


@triton.jit
def _next_leaf(z, previous, column, threshold, result, n, d, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = row < n
    leaf = tl.load(previous + row, mask=ok, other=0)
    axis = tl.load(column + leaf, mask=ok, other=0)
    test = tl.load(threshold + leaf, mask=ok, other=0)
    digit = tl.load(z + row.to(tl.int64) * d + axis, mask=ok, other=0)
    tl.store(result + row, leaf * 2 + (digit > test).to(tl.int64), mask=ok)


# ---- Python reference-compatible shapes
def histogram(digits: Tensor, address: Tensor, residual: Tensor, nodes: int, bins: int) -> Tensor:
    """Return a [candidates, nodes, bins, 2 * classes] integer histogram."""
    d, n = digits.shape
    channels = residual.size(0)
    if (not digits.is_cuda or not 0 < n < 32768 or not 1 <= nodes <= 512 or bins not in (32, 64, 128)
            or residual.shape != (channels, n) or channels % 2 or not 4 <= channels <= 20
            or address.shape != (n,) or not (digits.device == address.device == residual.device)):
        raise ValueError("Expected CUDA inputs under the bounded fixed-point budget")
    block = 128
    hist = torch.zeros(d, nodes, bins, channels, device=digits.device, dtype=torch.int32)
    stats = _fixed(residual, n).contiguous()
    _histogram[(triton.cdiv(n, block), d)](
        digits.contiguous(), address.contiguous(), stats, hist, n, nodes * bins,
        bins, channels, triton.next_power_of_2(channels), block,
    )
    return hist


def split(
    digits: Tensor, address: Tensor, residual: Tensor, nodes: int, bins: int, ridge: float, stable: bool = True,
) -> tuple[Tensor, Tensor]:
    """Fuse scatter indices, prefix gains and within-candidate threshold reduction."""
    if not stable or ridge <= 0:
        raise ValueError("Only fixed-point sums with positive ridge are implemented")
    d = digits.size(0)
    hist = histogram(digits, address, residual, nodes, bins)
    gain = torch.empty(d, nodes, device=digits.device)
    cutoff = torch.empty(d, nodes, dtype=torch.long, device=digits.device)
    _best[(d * nodes,)](hist, gain, cutoff, ridge, bins, residual.size(0) // 2, num_warps=1)
    index = gain.argmax(dim=0)
    return index, cutoff.gather(0, index[None])[0]


def step(z: Tensor, leaf: Tensor, column: Tensor, threshold: Tensor, rows: Tensor) -> Tensor:
    """Route each row directly from its current node to its next node."""
    n, d = z.shape
    if not z.is_cuda or rows.shape != leaf.shape or len(rows) != n or not z.is_contiguous():
        raise ValueError("Expected contiguous CUDA rows with aligned addresses")
    result = torch.empty_like(leaf)
    _next_leaf[(triton.cdiv(n, 256),)](z, leaf, column, threshold, result, n, d, 256)
    return result
