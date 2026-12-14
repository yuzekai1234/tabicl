"""Read more training rows before the frozen row encoder, on A800 only.

Used by study_rars_column_depth.py and study_rars_reg_column_depth.py.
The diagnostic explicitly pays for the extra work inside column attention.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import NamedTuple

import torch
from torch import Tensor

from _selective_neural_flops import CELL_LIMIT, NeuralSpec, ShapeTrace


# ---- One specification drives both attention directions and the independent shape check
MODES = ("native", "first", "last", "all", "repeat")


class Encoded(NamedTuple):
    """Column and row outputs retain exactly K support rows."""

    hidden: Tensor
    active: Tensor
    actual: Counter
    bill: dict[str, int]


def geometry(mode: str, k: int, n: int, q: int, blocks: int) -> tuple[int, list[tuple[int, int]]]:
    """Describe the input length, followed by the read and return lengths in each layer."""
    if mode not in MODES or min(q, k) <= 0 or k != (n+3)//4 or blocks < 2:
        raise ValueError("Invalid support or depth")
    r = {"native": k, "repeat": k*4}.get(mode, n)
    sizes = []
    for i in range(blocks):
        read = i == 0 if mode == "first" else i == blocks-1 if mode == "last" else True
        last = i == blocks-1 or mode == "first"
        sizes.append((r if read else k, (k if last else r)+q))
    return r, sizes


def bill(
    spec: NeuralSpec, mode: str, k: int, n: int, q: int, width: int, cell_limit: int = CELL_LIMIT,
) -> dict[str, int]:
    """Charge omitted rows only until their last actual column operation."""
    r, dimensions = geometry(mode, k, n, q, len(spec.col))
    base = spec.count(k, q, width, cell_limit=cell_limit)
    g = spec.groups(width)
    nc = math.ceil(g/max(1, cell_limit//(r+q)))
    counts = Counter(col_stem=(r+q)*g*spec.stem, col_label=r*spec.col_label)
    for (m, read, send), (keys, targets) in zip(spec.col, dimensions, strict=True):
        for layer, a, b in ((read, m, keys), (send, targets, m)):
            counts.update({"col_"+name: v for name, v in layer.costs(g, a, b, nc).items()})
    base.update(counts)
    return base


def _tile(
    col: torch.nn.Module, groups: Tensor, labels: Tensor, precision: str, sizes: list[tuple[int, int]], k: int, q: int,
) -> Tensor:
    z = col.in_linear(groups)
    r = labels.size(2)
    z[:, :, :r] = z[:, :, :r]+labels
    for i, (layer, (read, targets)) in enumerate(zip(col.tf_col.blocks, sizes, strict=True)):
        with torch.autocast(z.device.type, enabled=precision == "first" and i > 0):
            seed = layer.ind_vectors.expand(z.size(0), z.size(1), -1, -1)
            train = z[:, :, :read]
            summary = layer.multihead_attn1(seed, train, train)
            if z.size(2) != targets:
                if targets != k+q:
                    raise ValueError("Attempt to drop retained positions")
                z = torch.cat((z[:, :, :k], z[:, :, -q:]), 2)
            z = layer.multihead_attn2(z, summary, summary)
    if z.size(2) != k+q:
        raise ValueError("Omitted rows reached the row stage")
    return z


# ---- No additional labeled rows ever participate in the row module or ICL
@torch.no_grad()
def encode(
    model: torch.nn.Module,
    config,
    x: Tensor,
    labels: Tensor,
    k: int,
    mode: str,
    precision: str,
    cell_limit: int = CELL_LIMIT,
) -> Encoded:
    """Take (support, omitted, queries) and their training labels in that order."""
    col, row, spec = model.col_embedder, model.row_interactor, NeuralSpec.read(model)
    if (precision not in ("first", "fp32") or x.ndim != 2 or labels.ndim != 1
            or labels.device != x.device or not cell_limit > 0):
        raise ValueError("Context or precision mismatch")
    n, q, width = len(labels), len(x)-len(labels), x.size(1)
    r, dimensions = geometry(mode, k, n, q, len(spec.col))
    if mode in ("native", "repeat"):
        repeats = r//k
        x = torch.cat((x[:k].repeat(repeats, 1), x[n:]))
        labels = labels[:k].repeat(repeats)
    if len(labels) != r or len(x) != r+q:
        raise ValueError("Incompatible column lengths")
    y = labels[None]
    with ShapeTrace(model).capture() as trace:
        groups = col.feature_grouping(x[None])
        g, t, cls = groups.size(2), k+q, row.num_cls
        nt = max(1, cell_limit//len(x))
        target = col.y_encoder(y.float() if model.max_classes else y.float().unsqueeze(-1)).unsqueeze(1)
        output = None
        for start in range(0, g, nt):
            features = groups[:, :, start:start+nt].transpose(1, 2)
            values = _tile(col, features, target, precision, dimensions, k, q)
            if output is None:
                dtype = values.dtype if config.ROW_CONFIG.use_amp else torch.float32
                output = torch.empty(1, t, g+cls, values.size(-1), device=x.device, dtype=dtype)
            output[:, :, cls+start:cls+start+nt] = values.transpose(1, 2)
            del values
        del target, groups
        output[:, :, :cls] = row.cls_tokens
        window = max(1, cell_limit//(g+cls))
        with torch.autocast(x.device.type, enabled=config.ROW_CONFIG.use_amp):
            hidden = torch.cat([row._aggregate_embeddings(part) for part in output.split(window, 1)], 1)
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            active = model.icl_predictor.prepare_repr_cache(hidden[:, :k].clone(), y[:, :k])
    costs = bill(spec, mode, k, n, q, width, cell_limit)
    expected = {key: value if key.startswith(("col_", "row_")) or key == "icl_label" else 0
                for key, value in costs.items()}
    trace.verify(expected)
    return Encoded(hidden, active, trace.actual, costs)
