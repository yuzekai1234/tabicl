"""Retrieval features calibrated from support only, without a second full encoder pass."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._selective import RowMemory


def _calibrate(keys: Tensor, ids: Tensor, target: Tensor, ridge: float = 0.02) -> Tensor:
    """Predict the source-to-query displacement from M paired support encodings.

    The ridge model fits the *difference* between two views. An intercept
    accounts for the mean displacement. Use the smaller M-by-M dual system,
    with M bounded independently of N. No query rows enter the fit.
    """
    x = F.normalize(keys.float(), dim=-1)
    delta = F.normalize(target.float(), dim=-1) - x[ids]
    center = x[ids].mean(0, keepdim=True)
    mean = delta.mean(0, keepdim=True)
    sampled = x[ids] - center
    gram = sampled @ sampled.T
    gram.diagonal().add_(ridge)
    coef = torch.linalg.solve(gram, delta - mean)
    return x + mean + ((x - center) @ sampled.T) @ coef


def routing_pair(memory: RowMemory, geometry: str) -> tuple[Tensor, Tensor]:
    """Return support and query routing keys, keeping the original ICL inputs intact."""
    device = memory.keys.device
    with torch.autocast(device_type=device.type, enabled=False):
        if geometry == "dual":
            if memory.query_keys is None:
                raise ValueError("Dual retrieval requires query-side support keys")
            return memory.query_keys, memory.query
        if geometry == "cal":
            if memory.probe_ids is None:
                raise ValueError("Calibration requires paired support probes")
            target = memory.probe_keys
            if target is None:
                target = memory.query_keys[memory.probe_ids]
            return _calibrate(memory.keys, memory.probe_ids, target), memory.query
        if geometry == "raw":
            if memory.raw is None:
                raise ValueError("Feature-based retrieval needs preprocessed inputs")
            n = len(memory.support)
            x = memory.raw.float()
            scale, mean = torch.std_mean(x[:n], dim=0, correction=0)
            # A constant coordinate preserves radial information in cosine geometry.
            z = (x - mean) / scale.clamp_min(1e-5)
            z = F.pad(z.clamp(-6, 6), (0, 1), value=z.size(1) ** 0.5)
            return z[:n], z[n:]
        if geometry == "center":
            # A cheap control. Subtract between-class offsets from each support.
            y = memory.labels
            keys = memory.keys.float()
            counts = torch.bincount(y, minlength=memory.n_classes)
            means = keys.new_zeros((memory.n_classes, keys.size(1))).index_add_(0, y, keys)
            means /= counts.clamp_min(1)[:, None]
            return keys - means[y] + keys.mean(0), memory.query
        if geometry == "base":
            return memory.keys, memory.query
        raise ValueError(f"Unknown retrieval geometry: {geometry}")
