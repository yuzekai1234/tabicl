"""Class evidence from an N-row feature memory with only K heavy support encodings.

All real features and labels contribute to per-column statistics, query-adaptive
distance weights and class votes. No inactive support needs a transformer row
representation. The selected support and queries follow the pretrained encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._transport import _gather
from ._selective import RowMemory, stratified_indices
from .inference_config import InferenceConfig
from .learning import ICLearning
from .tabicl import TabICL


# ---- Global column guidance
def _association(x: Tensor, one_hot: Tensor) -> Tensor:
    """Fraction of variance explained by class means for each column."""
    centered = x - x.mean(1, keepdim=True)
    counts = one_hot.sum(1).clamp_min(1)
    sums = one_hot.transpose(1, 2) @ centered
    between = (sums.square() / counts[..., None]).sum(1)
    total = centered.square().sum(1)
    return (between / total.clamp_min(1e-6)).clamp(0, 1)


def _columns(x: Tensor, cols: Tensor) -> Tensor:
    return x.gather(-1, cols[:, None].expand(-1, x.size(1), -1))


@dataclass
class FeatureMemory:
    """Preprocessed support feature keys, class indicator values and global descriptors."""

    mean: Tensor
    scale: Tensor
    cols: Tensor
    valid: Tensor
    stats: Tensor
    z: Tensor
    values: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, limit: int) -> FeatureMemory:
        """Keep all rows. Select at most limit feature axes for the cheap metric."""
        if x.ndim != 3 or x.shape[:2] != y.shape or not x.size(1) or not x.size(2):
            raise ValueError("Expected one feature row per support label")
        with torch.autocast(device_type=x.device.type, enabled=False):
            batch, n, d = x.shape
            scale, mean = torch.std_mean(x.float(), dim=1, correction=0, keepdim=True)
            valid = scale[:, 0] > 1e-5
            scale = scale.clamp_min(1e-5)
            z = ((x.float() - mean) / scale).clamp(-4, 4)
            values = F.one_hot(y.long(), classes).float()
            linear = _association(z, values)
            radial = _association(z.abs(), values)
            nonlinear = _association(z.tanh(), values)
            if d > limit:
                # Only the parallel distance path is capped. The active transformer
                # continues to see every column, including rare interactions.
                relevance = (linear + radial + nonlinear).masked_fill(~valid, -1.0)
                cols = relevance.topk(limit, dim=-1).indices
            else:
                cols = torch.arange(d, device=x.device).expand(batch, -1)
            width = valid.float().sum(-1, keepdim=True).clamp_min(1)
            stats = torch.stack((
                (1 + n * linear).log() * 0.25,
                (1 + n * radial).log() * 0.25,
                (1 + n * nonlinear).log() * 0.25,
                z.abs().mean(1),
                z.pow(3).mean(1) * 0.25,
                z.pow(4).mean(1) * 0.125,
                (z.abs() < 0.05).float().mean(1),
                (z.abs() > 2).float().mean(1),
                width.log().expand(-1, d) * 0.25,
                torch.full_like(linear, math.log(n) * 0.125),
            ), dim=-1)
            stats = _gather(stats, cols)
            return cls(_columns(mean, cols), _columns(scale, cols), cols, valid.gather(1, cols),
                       stats, _columns(z, cols), values)

    def transform(self, x: Tensor) -> Tensor:
        """Map queries through training-only statistics and shared feature axes."""
        return ((_columns(x.float(), self.cols) - self.mean) / self.scale).clamp(-4, 4)


# ---- Batched RBF label kernel
def _pack(z: Tensor, labels: Tensor, heads: int) -> tuple[Tensor, Tensor]:
    """One precomputed key and class value per support, shared across heads."""
    width = 8 * math.ceil(max(2 * z.size(-1), labels.size(-1), 16) / 8)
    k = F.pad(torch.cat((z, z.square()), dim=-1), (0, width - 2 * z.size(-1)))
    v = F.pad(labels, (0, width - labels.size(-1)))
    return k[:, None].expand(-1, heads, -1, -1), v[:, None].expand(-1, heads, -1, -1)


def _read_votes(
    query: Tensor,
    weights: Tensor,
    temperature: Tensor,
    full: tuple[Tensor, Tensor],
    active: tuple[Tensor, Tensor],
    classes: int,
) -> tuple[Tensor, Tensor]:
    """Realize negative weighted squared distance as one dot product per pair.

    The omitted term -sum_j w_j q_j^2 is constant across a softmax row.
    Form scores in FP32 for stable large inverse temperatures and near ties.
    """
    with torch.autocast(device_type=query.device.type, enabled=False):
        weights = weights.float() * temperature.float()[None, :, None, None]
        weights = weights.expand(-1, -1, query.size(1), -1)
        q = torch.cat((2 * query.float()[:, None] * weights, -weights), dim=-1)
        q = F.pad(q, (0, full[0].size(-1) - q.size(-1)))
        all_votes = F.scaled_dot_product_attention(q, *full, scale=1.0)[..., :classes]
        selected = F.scaled_dot_product_attention(q, *active, scale=1.0)[..., :classes]
        return all_votes, selected


class FeatureReader(nn.Module):
    """Guide per-query feature distances with support statistics and deep hidden states.

    Parameters
    ----------
    dim : int
        Hidden dimension in the pretrained ICL blocks.
    classes : int
        Output width, including class slots missing from a particular context.
    depths : tuple of int
        Zero-based ICL blocks receiving a difference in label evidence.
    heads, rank : int
        Number of metrics and dimension of a metric's column descriptors.
    limit : int
        Maximum number of feature coordinates used by a metric, up to 128.
    scope : {"query", "both"}
        Update only queries or both the active context and queries.
    """

    def __init__(
        self,
        dim: int,
        classes: int,
        depths: tuple[int, ...],
        heads: int = 4,
        rank: int = 8,
        limit: int = 64,
        scope: str = "query",
    ):
        super().__init__()
        if (not depths or min(depths) < 0 or list(depths) != sorted(set(depths))
                or min(dim, heads, rank, limit) < 1 or classes < 2 or limit > 128 or scope not in ("query", "both")):
            raise ValueError("Invalid metric reader config")
        self.config = dict(dim=dim, classes=classes, depths=tuple(depths), heads=heads, rank=rank, limit=limit,
                           scope=scope)
        self.classes, self.heads, self.rank, self.scope = classes, heads, rank, scope
        self.columns = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, heads * (rank + 1)))
        self.route = nn.ModuleDict()
        self.output = nn.ModuleDict()
        self.log_scale = nn.ParameterDict()
        for i in depths:
            layer = str(i)
            self.route[layer] = nn.Linear(dim, heads * rank, bias=False)
            self.output[layer] = nn.Linear(2 * heads * classes, dim, bias=False)
            nn.init.zeros_(self.output[layer].weight)
            self.log_scale[layer] = nn.Parameter(torch.linspace(math.log(1), math.log(128), heads))

    def _weights(self, layer: str, state: Tensor, descriptors: Tensor, valid: Tensor) -> Tensor:
        h = self.route[layer](F.layer_norm(state, (state.size(-1),)))
        h = h.view(*h.shape[:2], self.heads, self.rank).transpose(1, 2)
        logit = h @ descriptors[..., :self.rank].transpose(-1, -2) / self.rank**0.5
        logit = logit + descriptors[..., -1].unsqueeze(2)
        return logit.float().masked_fill(~valid[:, None, None], -1e4).softmax(-1)

    def forward(
        self,
        predictor: ICLearning,
        hidden: Tensor,
        raw: Tensor,
        labels: Tensor,
        ids: Tensor,
        uniform: bool = False,
    ) -> Tensor:
        """Predict from K active pre-ICL-label embeddings followed by Q unlabeled embeddings.

        Labels and raw features are in original support order. All queries
        follow the support. Only labels for the N training rows are provided.
        """
        b, n = labels.shape
        k, q = ids.size(1), raw.size(1) - n
        if (k > n or k < 1 or q <= 0 or hidden.shape[:2] != (b, k + q)
                or self.config["depths"][-1] >= len(predictor.tf_icl.blocks)):
            raise ValueError("Active rows, query count or model depth mismatched")
        memory = FeatureMemory.fit(raw[:, :n], labels, self.classes, self.config["limit"])
        sx = _gather(memory.z, ids)
        qx = memory.transform(raw[:, n:])
        z = qx if self.scope == "query" else torch.cat((sx, qx), dim=1)
        full = _pack(memory.z, memory.values, self.heads)
        active = _pack(sx, _gather(memory.values, ids), self.heads)
        descriptor = self.columns(memory.stats)
        descriptor = descriptor.view(b, -1, self.heads, self.rank + 1).transpose(1, 2)
        support = hidden[:, :k] + predictor.y_encoder(labels.gather(1, ids).float())
        h = torch.cat((support, hidden[:, k:]), dim=1)
        for i, block in enumerate(predictor.tf_icl.blocks):
            layer = str(i)
            if layer in self.route:
                selected = h[:, k:] if self.scope == "query" else h
                if uniform:
                    weights = memory.valid.float()[:, None, None, :]
                    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
                else:
                    weights = self._weights(layer, selected, descriptor, memory.valid)
                scale = self.log_scale[layer].clamp(-2, 6).exp()
                p, s = _read_votes(z, weights, scale, full, active, self.classes)
                evidence = torch.cat((p - s, (p + 0.01).log() - (s + 0.01).log()), dim=-1)
                update = self.output[layer](evidence.transpose(1, 2).flatten(2))
                h = torch.cat((h[:, :k], selected + update), dim=1) if self.scope == "query" else h + update
            h = block(h, train_size=k)
        out = h[:, k:]
        return predictor.decoder(predictor.ln(out) if predictor.norm_first else out).float()

    @torch.no_grad()
    def logits(
        self,
        model: TabICL,
        x: Tensor,
        y: Tensor,
        config: InferenceConfig,
        n_classes: int,
        k: int,
        seed: int,
        uniform: bool = False,
    ) -> Tensor:
        """Encode just K support rows and Q queries while retaining all features and targets."""
        n = len(y)
        ids = stratified_indices(y.long(), k, seed)
        small = RowMemory.encode(model, torch.cat((x[ids], x[n:])), y[ids], config, n_classes)
        hidden = torch.cat((small.keys, small.query))[None]
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            pred = self(model.icl_predictor, hidden, x[None], y.long()[None], ids[None], uniform)
        return pred[0, :, :n_classes]
