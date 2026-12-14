"""Leave-one-probe-out regression in the latent query coordinates of a fixed active set.

Every probe is a neural query, absent from the support keys at every layer.
Use its label only for other rows. The intercept is unpenalized and the
slope penalty is fixed using the unlabeled probe features.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


# ---- Leave-one-out residuals from an exact ridge hat diagonal
@torch.no_grad()
def leave_one_out(x: Tensor, targets: Tensor, ridge: float) -> Tensor:
    """Predict the probe subset out of fold and predict external rows on the entire fit.

    Parameters
    ----------
    x : Tensor of shape (probes + queries, width)
        Hidden rows with the independent probes first.
    targets : Tensor of shape (probes, outputs)
        Training-only regression responses.
    ridge : float
        Absolute positive slope penalty held fixed when excluding one label.
    """
    n = len(targets)
    if (x.ndim != 2 or targets.ndim != 2 or not 1 < n < len(x) or ridge <= 0
            or targets.device != x.device or not x.size(1)):
        raise ValueError("Need separate probe and query rows with a positive penalty")
    with torch.autocast(x.device.type, enabled=False):
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        design, targets = x.to(dtype), targets.to(dtype)
        mean = design[:n].mean(0)
        z = design[:n] - mean
        cov = z.T @ z
        cov.diagonal().add_(ridge)
        chol = torch.linalg.cholesky_ex(cov).L
        projected = torch.linalg.solve_triangular(chol, z.T, upper=False)
        leverage = projected.square().sum(0)[:, None] + 1. / n
        response = targets.mean(0)
        weight = torch.linalg.solve_triangular(chol.T, projected @ (targets - response), upper=True)
        fitted = z @ weight + response
        probe = (fitted - leverage * targets) / (1. - leverage).clamp_min(1e-5)
        query = (design[n:] - mean) @ weight + response
        return torch.cat((probe, query))


def features(
    h: Tensor, truth: Tensor, logits: Tensor, classes: int, ridge: float,
) -> dict[str, Tensor]:
    """Construct held-out probability and error features in a shared linear solve."""
    if h.ndim != 2 or len(h) != len(logits) or logits.size(1) != classes:
        raise ValueError("Expected a matching query matrix and predictions")
    n = len(truth)
    x = F.layer_norm(h.float(), (h.size(1),))
    # Scale only on the support-side probes, even for a single incoming query.
    scale = x[:n].var(dim=0, correction=0).mean().clamp_min(1e-7).sqrt()
    target = F.one_hot(truth.long(), classes).float()
    error = target - logits[:n].float().softmax(1)
    fitted = leave_one_out(x / scale, torch.cat((target, error), 1), n * ridge)
    prob, delta = fitted.chunk(2, 1)
    clamp = prob.clamp(1e-4, 1. - 1e-4).log()
    return {"linear": prob, "loglinear": clamp - clamp.mean(1, keepdim=True), "error": delta}
