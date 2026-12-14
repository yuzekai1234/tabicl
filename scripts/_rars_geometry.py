"""Matched-norm interventions on a fixed pre-ICL displacement.

Use via study_rars_joint_rei.py and study_rars_reg_rei.py with mode geometry.
No labels, logits, class codes or fusion parameters enter these interventions.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F


def fields(h: Tensor, d: Tensor, order: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Keep row norms, intrinsic geometry, or native alignment in separate controls."""
    k = len(order)
    gen = torch.Generator(device=d.device).manual_seed(3817)

    def perm(n: int) -> Tensor:
        return torch.randperm(n, device=d.device, generator=gen)

    def random(x: Tensor) -> Tensor:
        return 2. * torch.randint(2, x.shape, device=x.device, generator=gen) - 1.

    def match(x: Tensor) -> Tensor:
        return F.normalize(x, dim=1) * d.norm(dim=1, keepdim=True)

    support = torch.arange(len(d), device=d.device)
    for fold in order.tensor_split(2):
        support[fold] = fold[perm(len(fold))]
    u = F.normalize(h.float(), dim=1)
    axes, independent = perm(d.size(1)), perm(d.size(1))
    yield "field", d
    yield "negative", -d
    yield "rotate", d[:, axes]
    yield "split", torch.cat((d[:k, axes], d[k:, independent]))
    yield "support", torch.cat((d[:k], torch.zeros_like(d[k:])))
    yield "query", torch.cat((torch.zeros_like(d[:k]), d[k:]))
    yield "inverted_support", torch.cat((-d[:k], d[k:]))
    yield "support_shuffled", d[support]
    yield "matched_shuffle", match(d[support])
    yield "sign_noise", d * random(d[:, :1])
    yield "sphere", match(random(d))
    yield "ray", match(random(d[:1]).expand_as(d))
    yield "constant", F.normalize(random(d[:1]), dim=1).expand_as(d) * (d[:k].norm() / k**.5)
    yield "unit", F.normalize(d, dim=1) * (d[:k].norm() / k**.5)
    yield "centered", d - d[:k].mean(0)
    yield "radial", match(u)
    tangent = d - u * (u*d).sum(1, keepdim=True)
    yield "tangent", tangent
    yield "tangent_match", match(tangent)
    yield "geodesic", F.normalize(h + tangent, dim=1) * h.float().norm(dim=1, keepdim=True) - h
