"""Estimate inactive row keys from real, labeled support anchors and a cheap feature map.

A diagnostic for saving both column and row computation. Only the selected rows
and test features go through the pretrained front end. All rows still contribute
to the shallow memory. The map is estimated independently for every task/view
using only training rows, with no optimization of the foundation model.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._reader import ResidualReader
from ._selective import RowMemory, stratified_indices
from .inference_config import InferenceConfig
from .tabicl import TabICL


def _design(raw: Tensor, labels: Tensor, classes: int) -> Tensor:
    """Bound cost in the column count while preserving univariate nonlinearities."""
    scale, mean = torch.std_mean(raw.float(), dim=0, correction=0)
    z = ((raw.float() - mean) / scale.clamp_min(1e-5)).clamp(-5, 5)
    if z.size(1) > 96:
        gen = torch.Generator(device=raw.device).manual_seed(113)
        z = z @ torch.randn(z.size(1), 96, generator=gen, device=z.device) / z.size(1)**0.5
    # A small set of knots plus interactions between label and feature.
    y = F.one_hot(labels.long(), classes).float()
    p = min(z.size(1), 160 // classes)
    interactions = (y[:, :, None] * z[:, None, :p]).flatten(1)
    return torch.cat((y * 4, z, z.abs(), (z - 1).relu(), (-1 - z).relu(), interactions), dim=1)


def lift_keys(
    raw: Tensor, y: Tensor, ids: Tensor, keys: Tensor, classes: int, mode: str, keep_active: bool = True,
) -> Tensor:
    """Fill in approximate support keys, optionally preserving the K active keys.

    Parameters
    ----------
    raw, y : Tensor
        Original preprocessed training rows and their labels, all N of them.
    ids, keys : Tensor
        K distinct training indices and their exact encoded rows, in matching order.
    classes : int
        Number of classes in this view.
    mode : {"ridge", "local"}
        A low-rank regression or a within-class local interpolation.
    keep_active : bool, default=True
        If false use the same approximation on selected and unselected keys.
    """
    if len(raw) != len(y) or len(ids) != len(keys) or not 1 <= len(ids) <= len(y):
        raise ValueError("Invalid support/anchor alignment")
    with torch.autocast(raw.device.type, enabled=False):
        u = _design(raw, y, classes)
        if mode == "ridge":
            x = u - u[ids].mean(0)
            t = keys.float()
            gram = x[ids].T @ x[ids]
            gram.diagonal().add_(max(0.2, 0.002 * len(ids)))
            coef = torch.linalg.solve(gram, x[ids].T @ (t - t.mean(0)))
            estimated = x @ coef + t.mean(0)
        elif mode == "local":
            # Standardized raw coordinates with an added offset to retain radial information.
            d = min(raw.size(1), 96)
            z = F.normalize(F.pad(u[:, classes:classes+d], (0, 1), value=d**0.5), dim=1)
            anchors = z[ids].T
            parts = []
            block = max(1, min(4096, 2**22 // len(ids)))
            for rows, labels in zip(z.split(block), y.split(block)):
                score = rows @ anchors
                score -= 3 * (labels[:, None] != y[ids]).float()
                sim, idx = score.topk(min(len(ids), 8))
                weights = (80 * sim).softmax(-1)
                parts.append((weights[:, :, None] * keys.float()[idx]).sum(1))
            estimated = torch.cat(parts)
        else:
            raise ValueError("Unknown lifting rule")
        estimated = estimated.to(keys.dtype)
        if keep_active:
            estimated[ids] = keys
        return estimated


@torch.no_grad()
def lifted_logits(
    model: TabICL,
    reader: ResidualReader,
    x: Tensor,
    y: Tensor,
    config: InferenceConfig,
    n_classes: int,
    k: int,
    seed: int,
    mode: str,
) -> Tensor:
    """Use a K-row encoder and reconstruct a shallow N-row memory on the fly."""
    ids = stratified_indices(y.long(), k, seed)
    n = len(y)
    active = RowMemory.encode(model, torch.cat((x[ids], x[n:])), y[ids], config, n_classes)
    matched = mode == "matched"
    keys = lift_keys(
        x[:n], y, ids, active.keys, n_classes, "ridge" if matched else mode, keep_active=not matched,
    )
    exact = (active.support[None], active.keys[None]) if matched else None
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        support = model.icl_predictor.prepare_repr_cache(keys.clone()[None], y[None])
        logits = reader(
            model.icl_predictor, support, keys[None], active.query[None], ids[None], raw=x[None], exact_active=exact,
        )
    return logits[0, :, :n_classes]
