"""A support-side residual adapter for sparse omitted-to-anchor messages.

All additional learned operations are applied once, before deep interaction.
The original support token remains the residual path. No summary tokens and
no query-dependent support activations are introduced.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._anchor_memory import AnchorMoments, assign_omitted
from .learning import ICLearning


# ---- Token-local gated residual
class AnchorAdapter(nn.Module):
    """Inject class and representation differences into a fixed set of real rows.

    Parameters
    ----------
    dim : int
        Frozen row width, including the ICL label embedding.
    width : int
        Bottleneck dimension of the one-pass adapter.
    geometry : {"keys", "raw"}
        Hash target-aware support rows or preprocessed input features.
    rounds, candidate_width, fanout : int
        Number of support-only hash orders, window length and retained neighbors.
    feature_only : bool
        Remove the explicit class histogram and shift of the anchor label.
    relative_limit : float
        Bound the residual norm as a fraction of the input norm. Zero disables the bound.
    """

    def __init__(
        self,
        dim: int,
        width: int = 96,
        geometry: str = "keys",
        rounds: int = 4,
        candidate_width: int = 8,
        fanout: int = 2,
        feature_only: bool = False,
        relative_limit: float = 0.,
    ):
        super().__init__()
        if (min(dim, width, rounds, candidate_width, fanout) < 1 or fanout > candidate_width
                or geometry not in ("raw", "keys") or not 0 <= relative_limit <= 1):
            raise ValueError("Invalid anchor adapter settings")
        self.config = dict(
            dim=dim, width=width, geometry=geometry, rounds=rounds, candidate_width=candidate_width, fanout=fanout,
        )
        if feature_only:
            self.config["feature_only"] = True
        if relative_limit:
            self.config["relative_limit"] = relative_limit
        self.features = nn.Linear(dim, width, bias=False)
        self.labels = nn.Linear(dim, width, bias=False)
        self.statistics = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))
        self.interaction = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.output = nn.Linear(width, dim, bias=False)
        self.gates = nn.Linear(width, 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)

    def forward(self, info: AnchorMoments, mode: str = "all") -> Tensor:
        """Return K adjusted rows. Empty receiving sets always contribute exactly zero."""
        if mode not in ("all", "count", "features", "labels", "global"):
            raise ValueError("Unknown residual ablation")
        h = info.active
        if mode == "global":
            return h
        scalar = info.scalars
        feature, label = info.features, info.label_mean
        if mode in ("count", "features") or self.config.get("feature_only", False):
            # Remove label statistics other than the active row prior.
            scalar = scalar.clone()
            scalar[..., 3:5] = 0
            label = torch.zeros_like(label)
        if mode in ("count", "labels"):
            scalar = scalar.clone()
            scalar[..., 6] = 0
            feature = torch.zeros_like(feature)
        if mode == "count":
            scalar[..., 5] = 0
        scale = h.float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
        code = self.features(feature / scale) + self.labels(label / scale) + self.statistics(scalar)
        hidden = self.interaction(code)
        gates = self.gates(hidden).float().tanh()
        # Direct vector gates and a learned low-rank transform start at zero.
        # The real anchor, including its original label, always survives.
        message = gates[..., :1] * feature + gates[..., 1:] * label
        message = message + scale * self.output(hidden).float() * scalar[..., 2:3]
        if self.config.get("relative_limit", 0.):
            # Smooth radial clipping. The derivative at zero is the identity.
            radius = scale * self.config["relative_limit"]
            message = message * torch.rsqrt(1 + message.square().mean(-1, keepdim=True) / radius.square())
        message = message.masked_fill(info.counts[..., None] <= 1, 0.)
        return h + message.to(h.dtype)

    def prepare(
        self,
        predictor: ICLearning,
        keys: Tensor,
        labels: Tensor,
        ids: Tensor,
        seed: int,
        raw: Tensor | None = None,
        shuffle: bool = False,
    ) -> AnchorMoments:
        """Aggregate omitted rows once, without query features or targets."""
        inputs = keys if self.config["geometry"] == "keys" else raw
        if inputs is None or inputs.shape[:2] != keys.shape[:2] or labels.shape != keys.shape[:2]:
            raise ValueError("Expected aligned support-only features and labels")
        edges = assign_omitted(
            inputs, ids, seed, self.config["rounds"], self.config["candidate_width"], self.config["fanout"],
        )
        if shuffle:
            edges = edges.shuffle(seed + 1)
        label_vectors = predictor.y_encoder(labels.float())
        return AnchorMoments.build(keys, labels, label_vectors, ids, edges, predictor.max_classes)


# ---- Single-pass student
def anchor_logits(
    predictor: ICLearning,
    adapter: AnchorAdapter,
    rows: Tensor,
    labels: Tensor,
    ids: Tensor,
    seed: int,
    raw: Tensor | None = None,
    observe: int = 0,
) -> tuple[Tensor, Tensor | None]:
    """Apply one message, then update only K real support rows and queries at each layer.

    If requested, return the active representations at an early block for
    supervision against the corresponding full-context teacher positions.
    """
    n, k = labels.size(1), ids.size(1)
    if not 0 <= observe <= len(predictor.tf_icl.blocks):
        raise ValueError("Invalid observation depth")
    message = adapter.prepare(predictor, rows[:, :n], labels, ids, seed, raw[:, :n] if raw is not None else None)
    active = adapter(message)
    h = torch.cat((active, rows[:, n:]), dim=1)
    probe = None
    for i, block in enumerate(predictor.tf_icl.blocks, start=1):
        h = block(h, train_size=k)
        if i == observe:
            probe = h[:, :k]
    query = h[:, k:]
    result = predictor.decoder(predictor.ln(query) if predictor.norm_first else query)
    return result.float(), probe


def representation_loss(student: Tensor, teacher: Tensor) -> Tensor:
    """Scale-independent error on the same active IDs, measured before decoding."""
    with torch.autocast(student.device.type, enabled=False):
        predicted = F.layer_norm(student.float(), (student.size(-1),))
        target = F.layer_norm(teacher.float(), (teacher.size(-1),))
        return F.mse_loss(predicted, target)
