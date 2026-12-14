"""Capture one histogram-tree step and replay within one fit.

The trace and its storage live only for the current table. Every invocation
includes the sort, sampling, warm-up tree and capture. Only the resulting
leaf tables are retained. Only the optional fused histogram requires JIT.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_boost import ResidualTables, _aggregate, _digits, _split, _step
from ._anchor_calibration import _center


# ---- One stream and stable workspaces for one trajectory
@torch.no_grad()
def fit_graph(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    stages: tuple[int, ...] = (4, 12, 32),
    depth: int = 5,
    bins: int = 32,
    candidates: int = 16,
    sample: int = 8192,
    ridge: float = 3.,
    rate: float = .35,
    *,
    capture: bool = True,
    stable: bool = False,
    fused_histogram: bool = False,
) -> ResidualTables:
    """Fit the same tree sequence with a single, table-local CUDA graph."""
    if (x.ndim != 2 or min(x.shape) < 1 or len(x) < 4 or y.shape != (len(x),) or not 2 <= classes <= 10
            or not 1 <= depth <= 10 or not 2 <= bins <= 256 or not 0 < rate <= 1 or ridge <= 0
            or not stages or list(stages) != sorted(set(stages)) or stages[0] < 1 or stages[-1] > 512
            or sample < 4 or candidates < 1 or y.device != x.device):
        raise ValueError("Invalid histogram graph settings")
    n, d = x.shape
    total, leaves = stages[-1], 1 << depth
    sample, candidates = min(sample, n), min(candidates, d)
    if 2 * classes * candidates * max(sample, bins * leaves // 2) > 1 << 25:
        raise ValueError("Histogram workspace budget exceeded")
    split, advance = _split, _step
    if fused_histogram:
        if (not x.is_cuda or torch.version.hip or not stable or bins not in (32, 64, 128)
                or sample >= 32768 or x.numel() >= 2**31):
            raise ValueError("The fused histogram backend requires a bounded stable fit on NVIDIA CUDA")
        from ._anchor_fused_histogram import _advance as advance, _split as split
    device = x.device
    capture = capture and x.is_cuda and total > 1
    g = torch.Generator(device=device).manual_seed(seed + 9109)
    x, y = x.float(), y.long()
    bias = _center((torch.bincount(y, minlength=classes).float() + 1.).log())
    target = F.one_hot(y, classes).float()
    scores = bias.expand(n, -1).clone()
    pos = (torch.arange(1, bins, device=device) * n // bins - 1).clamp_min(0)
    cuts = x.T.contiguous().sort().values[:, pos].contiguous()
    z = _digits(x, cuts)
    columns = z.new_zeros(total, leaves - 1)
    thresholds = torch.zeros_like(columns)
    tables = x.new_zeros(total, leaves, classes)
    rows = torch.arange(n, device=device)
    axes = z.new_empty(depth, candidates)
    fit = rows[:sample].clone()
    col_out, threshold_out = columns[0].clone(), thresholds[0].clone()
    values_out = tables[0].clone()

    def sample_tests() -> None:
        if sample < n:
            fit.copy_(torch.randperm(n, generator=g, device=device)[:sample])
        if d > candidates:
            for j in range(depth):
                axes[j].copy_(torch.randperm(d, generator=g, device=device)[:candidates])

    def build_one() -> None:
        prob = scores.softmax(1)
        residual = torch.cat((target - prob, prob * (1. - prob)), dim=1)
        small = residual[fit].T.contiguous()
        digits = z[fit].T.contiguous()
        leaf = z.new_zeros(n)
        for level in range(depth):
            nodes = 1 << level
            ix = axes[level] if d > candidates else None
            search = digits if ix is None else digits[ix]
            axis, value = split(search, leaf[fit], small, nodes, bins, ridge, stable)
            if ix is not None:
                axis = ix[axis]
            region = slice(nodes - 1, 2 * nodes - 1)
            col_out[region], threshold_out[region] = axis, value
            leaf = advance(z, leaf, axis, value, rows)
        grad, hess = _aggregate(residual, leaf, leaves, stable).chunk(2, dim=1)
        update = _center((grad / (hess + ridge)).clamp(-4., 4.)) * (rate * (classes - 1) / classes)
        scores.add_(update[leaf])
        values_out.copy_(update)

    def save(i: int) -> None:
        columns[i].copy_(col_out)
        thresholds[i].copy_(threshold_out)
        tables[i].copy_(values_out)

    if not capture:
        for i in range(total):
            sample_tests()
            build_one()
            save(i)
    else:
        with torch.cuda.device(device):
            caller = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                sample_tests()
                build_one()
                save(0)
                # No captured allocations or RNG state are shared across tables.
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    build_one()
                finally:
                    graph.capture_end()
                for i in range(1, total):
                    sample_tests()
                    graph.replay()
                    save(i)
            caller.wait_stream(stream)
    return ResidualTables(cuts, columns, thresholds, tables, bias, stages)
