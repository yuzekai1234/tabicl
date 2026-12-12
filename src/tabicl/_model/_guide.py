"""A task-specific key-to-label map for addressing shallow row memory.

Two small matrices per head summarize correlation over all supports and
deviation of the active subset from that correlation. They never depend on
test features or labels. Queries use the maps to change their routing BEFORE
the exact shallow search, not to replace its N paired key/value records.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _covariance(x: Tensor, y: Tensor) -> Tensor:
    """Population cross-covariance across rows for each task and head."""
    with torch.autocast(x.device.type, enabled=False):
        x, y = x.float(), y.float()
        x = x - x.mean(-2, keepdim=True)
        y = y - y.mean(-2, keepdim=True)
        return (x.transpose(-1, -2) @ y) / x.size(-2)


@dataclass
class GlobalGuide:
    """Global and underrepresented class-feature covariances in head coordinates."""

    complete: Tensor
    missing: Tensor

    @classmethod
    def fit(cls, key: Tensor, label: Tensor, ids: Tensor) -> GlobalGuide:
        """Build two compact maps from a support table, preserving autograd.

        Both inputs have shape (batch, heads, support, width). The second input
        projects only the label embedding. It contains no query information.
        """
        if key.shape != label.shape or not 1 <= ids.size(1) <= key.size(-2):
            raise ValueError("Expected aligned label and feature coordinates")
        ix = ids[:, None, :, None].expand(-1, key.size(1), -1, key.size(3))
        label = F.normalize(label.float(), dim=-1)
        full = _covariance(key, label)
        subset = _covariance(key.gather(2, ix), label.gather(2, ix))
        return cls(full, full - subset)

    def project(self, address: Tensor, route: nn.Linear) -> Tensor:
        """Condition the current lookup on both the full table and the active gap."""
        with torch.autocast(address.device.type, enabled=False):
            direction = F.normalize(address.float(), dim=-1)
            full = direction @ self.complete
            missing = direction @ self.missing
            # Normalize each head independently. A constant class or a
            # representative active set must still produce a bounded feature.
            pooled = torch.cat((F.normalize(full, dim=-1, eps=1e-3),
                                F.normalize(missing, dim=-1, eps=1e-3)), dim=-1)
        result = route(pooled.transpose(1, 2).flatten(2))
        return result.view(address.size(0), address.size(2), address.size(1), address.size(3)).transpose(1, 2)
