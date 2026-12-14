"""Recalibrate the shallow all-row predictor on self-excluded active addresses.

For study_selective_anchor_refit.py. The inside-out geometry and tree were
fitted entirely in U. K then sees a slightly different calibration problem:
some class proportions change, all addresses are restored, and its own vote
is always removed. Adjust only the final shallow prediction. No coefficients
estimated here affect any deep states. Never fit on external queries.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_exclusion import exclude_labels
from tabicl._model._anchor_posterior import OmittedPrior


# ---- Importance weighted ridge Newton iteration for a small additive correction
@torch.no_grad()
def correct(
    scores: Tensor, features: Tensor, y: Tensor, total: Tensor, penalty: float = 24.,
) -> Tensor:
    """Estimate an update on the first K rows alone using an inverse class propensity."""
    k, c = len(y), scores.size(1)
    if (scores.ndim != 2 or features.ndim != 3 or features.shape[:2] != scores.shape or not 0 < k <= len(scores)
            or y.shape != (k,) or total.shape != (c,) or penalty <= 0):
        raise ValueError("Expected a training prefix and full support class counts")
    x, z = features[:k], scores[:k]
    labels = y.long()
    target = torch.nn.functional.one_hot(labels, c).float()
    count = torch.bincount(labels, minlength=c)
    importance = (total.float() / count.clamp_min(1))[labels]
    importance = importance / importance.mean()
    p = x.size(2)
    w = scores.new_zeros(p)
    ridge = torch.eye(p, device=x.device) * penalty
    fractions = scores.new_tensor([1., .5, .25, .125, 0.])
    for _ in range(6):
        prob = (z + x @ w).softmax(1)
        error = (prob - target) * importance[:, None]
        grad = torch.einsum("ncp,nc->p", x, error) + penalty * w
        centered = x - (prob[..., None] * x).sum(1, keepdim=True)
        hess = centered.flatten(0, 1).T @ (centered * (prob * importance[:, None])[..., None]).flatten(0, 1)
        step = torch.linalg.solve_ex(hess + ridge, grad).result
        options = w[:, None] - step[:, None] * fractions
        logp = (z[..., None] + x @ options).log_softmax(1)
        loss = -(logp * (target * importance[:, None])[..., None]).sum((0, 1))
        loss += .5 * penalty * options.square().sum(0)
        w = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return _center(scores + features @ w)


# ---- Exactly the same one-bank geometry, full-address correction on K
RULES = ("raw", "both", "offset", "temperature", "affine", "diagonal", "terms", "rigid", "flexible")


def _terms(prior: OmittedPrior, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    labels, total = prior.exclusion
    k = len(labels)
    index = prior.index
    ids = torch.arange(len(index.book.x) - k, len(index.book.x), device=target.device)
    selected = exclude_labels(index, ids, labels, total)
    query = prior._design(index, prior.offset, None, target[k:])
    values = {key: torch.cat((value, query[key])) for key, value in selected.items()}
    if prior.tree is not None:
        values.update(prior.tree.terms(target))
    return torch.stack([values[key] for key in prior.reader.names], dim=-1), labels, total


@torch.no_grad()
def variants(
    prior: OmittedPrior, target: Tensor, shift: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Compare output calibration fits with no further active row updates."""
    design, labels, total = _terms(prior, target)
    raw = design @ prior.reader.weights
    n, c = raw.shape
    k = len(labels)
    base = raw + shift
    eye = torch.eye(c, device=raw.device)
    bias = (eye - 1. / c).expand(n, -1, -1)
    terms = design - design[:k].mean(0)
    affine = torch.cat((bias, base[..., None]), dim=-1)
    local = torch.cat((bias, torch.diag_embed(base)), dim=-1)
    rich = torch.cat((bias, terms), dim=-1)
    yield "raw", raw[k:]
    yield "both", base[k:]
    for name, x, penalty in (
        ("offset", bias, 24.), ("temperature", base[..., None], 24.), ("affine", affine, 24.),
        ("diagonal", local, 24.), ("terms", rich, 24.), ("rigid", rich, 240.), ("flexible", rich, 2.4),
    ):
        yield name, correct(base, x, labels, total, penalty)[k:]
