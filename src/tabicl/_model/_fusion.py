"""A class-symmetric readout of ordinary TabICL and two nested feature memories.

Only K supports and Q queries pass through the transformer. The classifier
reads neighbors of each query on all rows and separately on the same K. A
small learned function of the deep probabilities and both empirical label
distributions controls the correction. Only downstream logits are supervised.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._metric import MetricMemory
from ._selective import RowMemory, read_context
from .learning import ICLearning
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Matched, multi-scale reads
SCALES = (1, 4, 16, 64)


def _posterior(scores: Tensor, y: Tensor, smoothing: Tensor) -> Tensor:
    """Use observed classes and identical unit pseudocounts in both memories."""
    batch, queries, n = scores.shape
    size = min(n, max(SCALES))
    order = scores.topk(size, dim=-1).indices
    neighbors = y.gather(1, order.flatten(1)).view(batch, queries, size)
    counts = F.one_hot(neighbors.long(), smoothing.size(1)).cumsum(2, dtype=torch.float32)
    scales = torch.tensor(SCALES, device=y.device, dtype=torch.long).clamp_max(size)
    return (counts[:, :, scales - 1] + smoothing[:, None, None]) / (scales[None, None, :, None] + 1)


@torch.no_grad()
def angular_evidence(
    raw: Tensor, labels: Tensor, ids: Tensor, classes: int,
) -> tuple[Tensor, Tensor]:
    """Map one or several tables to two arrays of shape (B, Q, scales, classes)."""
    batch, n = labels.shape
    active_y = labels.gather(1, ids)
    n_classes = labels.amax(1, keepdim=True) + 1
    valid = torch.arange(classes, device=raw.device) < n_classes
    smoothing = valid.float() / n_classes
    with torch.autocast(raw.device.type, enabled=False):
        std, mean = torch.std_mean(raw[:, :n].float(), dim=1, keepdim=True, correction=0)
        z = ((raw.float() - mean) / std.clamp_min(1e-5)).clamp(-6, 6)
        z = F.normalize(F.pad(z, (0, 1), value=math.sqrt(z.size(-1))), dim=-1)
        bank = z[:, :n].transpose(1, 2)
        chunk = min(1024, max(1, (1 << 23) // (batch * n)))
        complete, active = [], []
        for q in z[:, n:].split(chunk, dim=1):
            scores = q @ bank
            selected = scores.gather(2, ids[:, None].expand(-1, len(q[0]), -1))
            complete.append(_posterior(scores, labels, smoothing))
            active.append(_posterior(selected, active_y, smoothing))
        return torch.cat(complete, dim=1), torch.cat(active, dim=1)


# ---- Dynamic pooling
class EvidenceFusion(nn.Module):
    """Learn which scales to read and how to use evidence already seen by ICL.

    Parameters
    ----------
    width : int, default=32
        Hidden size of the function shared by all classes and scales.
    """

    def __init__(self, width: int = 32):
        super().__init__()
        if width < 1:
            raise ValueError("Expected a positive hidden size")
        self.config = dict(width=width)
        self.embed = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.decide = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.decide[-1].weight)
        nn.init.zeros_(self.decide[-1].bias)

    def combine(
        self,
        logits: Tensor,
        complete: Tensor,
        active: Tensor,
        labels: Tensor,
        k: int,
        temperature: float = 0.9,
        only: str = "both",
    ) -> Tensor:
        """Produce a zero-initialized, label-permutation-equivariant logit correction."""
        b, q, c = logits.shape
        n = labels.size(1)
        if (complete.shape != active.shape or complete.shape != (b, q, len(SCALES), c)
                or labels.size(0) != b or not 1 <= k <= n or temperature <= 0
                or only not in ("both", "pool", "delta")):
            raise ValueError("Expected matching posteriors and a valid active fraction")
        with torch.autocast(logits.device.type, enabled=False):
            n_classes = labels.amax(1) + 1
            valid = (torch.arange(c, device=labels.device) < n_classes[:, None])[:, None, None]
            prior = (F.one_hot(labels.long(), c).float().sum(1) + 1 / n_classes[:, None])
            prior = (prior / (n + 1))[:, None, None].expand_as(complete)
            scores = logits.float()[:, :, None] / temperature
            logp = scores.masked_fill(~valid, -1e4).log_softmax(-1).clamp_min(-16).expand_as(complete)
            full, small = complete.clamp_min(1e-7).log(), active.clamp_min(1e-7).log()
            pool = full - logp
            delta = full - small
            rank = torch.arange(len(SCALES), device=labels.device).float() / (len(SCALES) - 1)
            z = torch.stack((
                logp.exp(), complete, active, prior,
                logp * 0.25, full * 0.25, small * 0.25,
                pool.abs() * 0.25, delta.abs() * 0.25,
                rank[None, None, :, None].expand_as(complete),
                torch.full_like(complete, k / n),
                torch.full_like(complete, math.log(n) / 10),
            ), dim=-1)
            hidden = self.embed(z)
            mean = (hidden * valid[..., None]).sum(3) / n_classes[:, None, None, None]
            peak = hidden.masked_fill(~valid[..., None], -torch.inf).amax(3)
            policy = self.decide(torch.cat((mean, peak), dim=-1))
            attention = policy[..., :1].softmax(2)
            pool_weight = 0.7 * policy[..., 1:2].tanh() if only != "delta" else 0
            delta_weight = 0.5 * policy[..., 2:3].tanh() if only != "pool" else 0
            shift = (attention * (pool_weight * pool + delta_weight * delta)).sum(2)
            # Exclude padded classes when centering and never write their logits.
            mask = valid[:, :, 0]
            center = (shift * mask).sum(-1, keepdim=True) / n_classes[:, None, None]
            return logits.float() + temperature * (1 - k / n) * (shift - center) * mask

    def forward(
        self, predictor: ICLearning, hidden: Tensor, raw: Tensor, labels: Tensor, ids: Tensor,
    ) -> Tensor:
        """Train the small readout only. The entire transformer is frozen."""
        k = ids.size(1)
        with torch.no_grad():
            logits = predictor._icl_predictions(hidden, labels.gather(1, ids).float())[:, k:].float()
            complete, active = angular_evidence(raw, labels, ids, logits.size(-1))
        return self.combine(logits, complete, active, labels, k)

    @torch.no_grad()
    def logits(
        self,
        model: TabICL,
        x: Tensor,
        y: Tensor,
        ids: Tensor,
        cfg: InferenceConfig,
        classes: int,
        seed: int,
        nca: bool = False,
        only: str = "both",
        temperature: float = 0.9,
    ) -> Tensor:
        """Use exact K-row representations plus raw support memory in one evaluation view."""
        n = len(y)
        small = RowMemory.encode(model, torch.cat((x[ids], x[n:])), y[ids], cfg, classes)
        with torch.autocast(x.device.type, enabled=cfg.ICL_CONFIG.use_amp):
            logits = read_context(model.icl_predictor, small.support[None], small.query[None], classes)
        if nca:
            index = MetricMemory.fit(x[:n], y, classes, seed)
            subset = MetricMemory(
                index.bank[ids], index.labels[ids], classes, index.mean, index.scale, index.precision,
            )
            complete = index.lookup(x[n:]).complete[None]
            active = subset.lookup(x[n:]).complete[None]
        else:
            complete, active = angular_evidence(x[None], y.long()[None], ids[None], classes)
        return self.combine(logits, complete, active, y.long()[None], len(ids), temperature, only)[0]
