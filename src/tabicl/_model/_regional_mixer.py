"""Class- and region-equivariant aggregation for disjoint local contexts.

Input features are raw support counts, routing mass and the local expert
outputs. Learn a bounded correction to the logarithmic pool. Both the base
pool and its correction are computed for each query independently, in FP32.
No prediction-time batch statistics or query labels are used.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


# ---- Residual model
class RegionalMixer(nn.Module):
    """Estimate the effect of region-specific prior shifts and disagreement.

    Parameters
    ----------
    width : int, default=32
        Width of shared nonlinear projections. Parameter count is independent
        of support, query, region and class counts.
    temperature : float, default=0.9
        Softmax temperature of the local estimators.

    Notes
    -----
    The final MLP predicts a coefficient for the centered class log score
    and for the prior shift. The correction vanishes when all routed
    experts agree and have the same prior as the complete support. The
    output is in the original logits' units, before applying temperature.
    """

    def __init__(self, width: int = 32, temperature: float = 0.9):
        super().__init__()
        if width < 1 or temperature <= 0:
            raise ValueError("Invalid aggregation settings")
        self.temperature = temperature
        self.config = dict(width=width, temperature=temperature)
        self.features = nn.Sequential(nn.Linear(10, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.final = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 2))
        nn.init.zeros_(self.final[-1].weight)
        nn.init.zeros_(self.final[-1].bias)

    def forward(
        self,
        logits: Tensor,
        mass: Tensor,
        counts: Tensor,
        prior: Tensor,
    ) -> Tensor:
        """Return corrected logits with no support-side trainable transformer.

        Parameters
        ----------
        logits : Tensor of shape (batch, queries, regions, classes)
            Pre-temperature expert scores in a shared class order.
        mass : Tensor of shape (batch, queries, regions)
            Nonnegative query-dependent routing weights summing to one.
        counts : Tensor of shape (batch, regions, classes)
            Actual selected class counts within each deep context.
        prior : Tensor of shape (batch, classes)
            Original support frequencies, before selecting rows.
        """
        if (logits.ndim != 4 or not logits.size(1) or not logits.size(2) or mass.shape != logits.shape[:3]
                or counts.shape != logits[:, 0].shape
                or prior.shape != logits[:, 0, 0].shape or logits.size(-1) < 2):
            raise ValueError("Mismatched logits, weights, support counts or prior")
        with torch.autocast(logits.device.type, enabled=False):
            z, w = logits.float(), mass.float().unsqueeze(-1)
            base = (z * w).sum(2)
            # Mask unused vocabulary slots of the synthetic classifier.
            valid = (prior > 0)[:, None, None, :]
            logp = (z / self.temperature).masked_fill(~valid, -1e4).log_softmax(-1).clamp_min(-24.)
            logmean = (logp * w).sum(2, keepdim=True)
            diff = logp - logmean
            pooled = (base / self.temperature).unsqueeze(2).masked_fill(~valid, -1e4).softmax(-1)
            freq = prior.float().clamp_min(1e-8)[:, None, None]
            local = counts.float()[:, None]
            ratio = (local + freq) / (local.sum(-1, keepdim=True) + 1.)
            shift = (ratio.log() - freq.log()).clamp(-6., 6.)
            entropy = -(logp.exp() * logp).sum(-1, keepdim=True)
            gap = (logp.exp() * w).sum(2, keepdim=True).clamp_min(1e-20).log() - logmean
            features = (
                logp.clamp_min(-12.) / 4, logmean.clamp_min(-12.) / 4, diff.clamp(-6., 6.) / 2,
                logp.exp(), pooled, w, entropy, freq.log().clamp_min(-12.) / 4, shift / 2,
                gap.clamp(0., 6.) / 2,
            )
            h = self.features(torch.stack(torch.broadcast_tensors(*features), dim=-1))
            across_regions = (h * w[..., None]).sum(2, keepdim=True).expand_as(h)
            across_labels = (h * pooled[..., None]).sum(3, keepdim=True).expand_as(h)
            coefficient = self.final(torch.cat((h, across_regions, across_labels), dim=-1)).tanh()
            residual = coefficient[..., 0] * diff + coefficient[..., 1] * shift
            correction = 2 * ((residual * w).sum(2) / 2).tanh()
            return base + self.temperature * correction * valid[:, 0].float()
