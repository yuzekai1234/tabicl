"""Hold shallow teacher features fixed and progressively restrict neural work.

Use with study_selective_fixed_teacher.py. Project each active subset using
the original shallow half-fold membership, even when the restricted halves
now have different sizes. Query corrections are averages in one common
representation space, before a single deep neural prediction.
"""

from __future__ import annotations

import torch
from torch import Tensor

from _selective_dense_reader import _Block
from tabicl._model._anchor_posterior import Pullback


def _positions(n: int, ids: Tensor) -> Tensor:
    """Return a global-to-local mapping with -1 for omitted supports."""
    if (ids.ndim != 1 or not len(ids) or ids.dtype != torch.long or ids.min() < 0 or ids.max() >= n
            or len(torch.unique(ids)) != len(ids)):
        raise ValueError("Expected distinct original support indices")
    index = ids.new_full((n,), -1)
    index[ids] = torch.arange(len(ids), device=ids.device)
    return index


@torch.no_grad()
def _restricted(blocks: list[_Block], n: int, ids: Tensor, h: Tensor) -> Tensor:
    """Reestimate the charts on K while retaining the archived scores and masks."""
    if (h.ndim != 3 or h.size(0) != 1 or len(ids) >= h.size(1) or len(blocks) != 4
            or not torch.equal(torch.cat([b.ids for b in blocks]).sort().values, torch.arange(n, device=h.device))):
        raise ValueError("Expected the same four complete shallow groups")
    positions = _positions(n, ids)
    k = len(ids)
    x = h[0]
    write = torch.zeros_like(x, dtype=torch.float32)
    queries = []
    for group in blocks:
        m, msg = len(group.ids), group.message
        if msg.active != m or len(msg.scores) != m + len(x) - k or msg.fold_order is None:
            raise ValueError("Missing teacher fold or query")
        where = positions[group.ids]
        for fold in msg.fold_order.tensor_split(2):
            inside = fold[where[fold] >= 0]
            if len(inside) < 2:
                raise ValueError("Too few retained anchors in a calibration half")
            loc = where[inside]
            hidden, z = x[loc], msg.scores[inside]
            write[loc] = msg.gain * Pullback.fit(hidden, z).message(hidden, z)
        visible = torch.where(where >= 0)[0]
        chart = Pullback.fit(x[where[visible]], msg.scores[visible])
        queries.append(msg.gain * chart.message(x[k:], msg.scores[m:]))
    write[k:] = torch.stack(queries).mean(0)
    return write[None]


def _subset(h: Tensor, n: int, ids: Tensor) -> Tensor:
    """Keep K support rows in declared order and all Q external rows."""
    return torch.cat((h[:, ids], h[:, n:]), 1)
