"""Analytic query corrections in a frozen classifier's logit tangent space.

No deep teacher, parameter optimization or backpropagation is needed.
The requested class displacement is centered to remove the softmax null
direction. For each query solve a C by C damped inverse problem with the
frozen GELU decoder and its own LayerNorm derivative.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_calibration import _center
from tabicl._model.learning import ICLearning


# ---- Output map and its class differences
@torch.no_grad()
def decode(model: ICLearning, h: Tensor, c: int, temperature: float) -> Tensor:
    """Read native class scores at an internal layer in float32."""
    if h.ndim != 2 or not 2 <= c <= model.max_classes or temperature <= 0:
        raise ValueError("Need query states, native classes and a positive temperature")
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        return model.decoder(model.ln(h) if model.norm_first else h)[:, :c] / temperature


@torch.no_grad()
def jacobian(model: ICLearning, h: Tensor, c: int, temperature: float) -> Tensor:
    """Differentiate the mean-centered C logits analytically for one chunk."""
    first, gelu, last = model.decoder
    if not isinstance(gelu, torch.nn.GELU) or gelu.approximate != "none":
        raise ValueError("Require the exact GELU activation")
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        a = first(model.ln(h) if model.norm_first else h)
        slope = .5 * (1. + (a * .7071067811865476).erf()) + .3989422804014327 * a * (-.5 * a.square()).exp()
        raw = last.weight[:c].float() / temperature
        rows = raw - raw.mean(0)
        grad = (slope[:, None] * rows) @ first.weight.float()
        if model.norm_first:
            centered = _center(h)
            inv = torch.rsqrt(centered.square().mean(1, keepdim=True) + model.ln.eps)
            normalized = (centered * inv)[:, None]
            if model.ln.weight is not None:
                grad = grad * model.ln.weight
            grad = inv[:, None] * (_center(grad) - normalized * (normalized * grad).mean(-1, keepdim=True))
        return grad


# ---- Small constrained displacement
@torch.no_grad()
def move(
    model: ICLearning,
    h: Tensor,
    displacement: Tensor,
    temperature: float,
    gain: float,
    damping: float,
    limit: float,
) -> Tensor:
    """Change only the supplied states, with a per-row relative norm budget."""
    if (h.ndim != 2 or not len(h) or displacement.ndim != 2 or len(displacement) != len(h)
            or not 2 <= displacement.size(1) <= model.max_classes or temperature <= 0
            or damping <= 0 or limit <= 0):
        raise ValueError("Invalid decoder displacement or regularizer")
    if gain == 0.:
        return h
    c = displacement.size(1)
    batch = max(1, (1 << 22) // (c * h.size(1)))
    output = []
    with torch.autocast(h.device.type, enabled=False):
        for z, correction in zip(h.split(batch), displacement.split(batch)):
            j = jacobian(model, z, c, temperature)
            gram = j @ j.transpose(1, 2)
            diag = gram.diagonal(dim1=1, dim2=2)
            diag.add_(damping * diag.mean(1, keepdim=True).clamp_min(1e-8))
            dual = torch.linalg.solve_ex(gram, _center(correction.float()).unsqueeze(2)).result
            delta = gain * (j.transpose(1, 2) @ dual).squeeze(2)
            bound = limit * _center(z.float()).norm(dim=1, keepdim=True)
            weight = (bound / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
            output.append((z.float() + weight * delta).to(h.dtype))
    return torch.cat(output)
