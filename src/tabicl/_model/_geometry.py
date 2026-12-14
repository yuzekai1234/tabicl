"""Label-free support metric for dynamic retrieval on mixed numerical features."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class FeatureMetric:
    """Standardization and bounded angular feature map, fit exclusively on support."""

    mean: Tensor
    scale: Tensor
    constant: Tensor
    projection: Tensor | None

    @classmethod
    def fit(cls, raw: Tensor) -> FeatureMetric:
        """Fit per-table moments and an optional fixed-width sketch for wide tables."""
        with torch.autocast(device_type=raw.device.type, enabled=False):
            scale, mean = torch.std_mean(raw.float(), dim=1, correction=0, keepdim=True)
            d = raw.size(-1)
            constant = (scale > 1e-5).sum(-1, keepdim=True).float().clamp_min(1).sqrt()
            # Keep typical tables exact. Limit raw-key width to 64 channels,
            # independent of the number of columns. A private RNG leaves all
            # support sampling and query processing deterministic.
            proj = None
            if d > 63:
                g = torch.Generator(device=raw.device).manual_seed(917)
                proj = torch.randn(d, 63, generator=g, device=raw.device) / 63**0.5
            return cls(mean, scale.clamp_min(1e-5), constant, proj)

    def transform(self, x: Tensor) -> Tensor:
        """Use an extra coordinate to retain radial information and pad for fused attention."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = ((x.float() - self.mean) / self.scale).clamp(-6, 6)
            if self.projection is not None:
                z = z @ self.projection
            z = torch.cat((z, self.constant.expand(-1, z.size(1), -1)), dim=-1)
            return F.pad(F.normalize(z, dim=-1), (0, (-z.size(-1)) % 8))
