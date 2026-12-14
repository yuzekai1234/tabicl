"""Can native label embeddings account for a posterior displacement?

    python scripts/study_selective_label_space.py --name a258_dev --devices 3 --development --execute
    python scripts/study_selective_label_space.py --name a258_dev --summary space_258_dev --trace a220_trace

A800 protocol a258. Keep the original labels for column encoding. Only
manipulate the state presented to the first ICL block. Soft-label controls
linearly replace the ICL label projection, leaving the learned bias intact.
Angle controls keep the original label and match each displacement norm.
The procedure does not use query labels, task names or evaluation scores.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Geometry of differences between categorical label embeddings
SHARED = ("late", "dual", "suppdual", "querydual")
RULES = SHARED + (
    "parallel", "orthogonal", "rotate", "soft25", "soft50", "soft100",
    "soft25query", "soft50query", "soft100query", "dirk", "dirq", "dirboth",
)


def _project(d: Tensor, w: Tensor) -> Tensor:
    """Project onto span{w_i - w_0}, including rank-deficient matrices."""
    contrast = (w[1:] - w[:1]).double()
    _, s, vt = torch.linalg.svd(contrast, full_matrices=False)
    active = s > s.max() * torch.finfo(contrast.dtype).eps * max(contrast.shape)
    basis = (vt * active[:, None]).float()
    return (d.float() @ basis.T) @ basis


def _directions(d: Tensor, scores: Tensor, order: Tensor, w: Tensor) -> Tensor:
    k = len(order)
    prob = scores.softmax(1)
    z = prob.clone()
    for fold in order.tensor_split(2):
        z[fold] = prob[fold] - prob[fold].mean(0)
    z[k:] = prob[k:] - prob[:k].mean(0)
    axis = z @ w
    norm = axis.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1.e-8, axis / norm.clamp_min(1.e-8) * d.norm(dim=-1, keepdim=True), 0.)


@torch.no_grad()
def _edits(
    d: Tensor, z: Tensor, order: Tensor, weight: Tensor, y: Tensor, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict]]:
    k, c = len(y), z.size(1)
    if (d.ndim != 2 or z.ndim != 2 or len(z) != len(d) or not 2 <= k < len(d)
            or y.ndim != 1 or order.shape != (k,) or weight.shape != (c, d.size(1)) or c < 2):
        raise ValueError("Need the matched columns of the label encoder and both row groups")
    w = weight.float()
    kzero, qzero = torch.zeros_like(d[:k]), torch.zeros_like(d[k:])
    yield "late", None, {}
    yield "dual", d, {}
    yield "suppdual", torch.cat((d[:k], qzero)), {}
    yield "querydual", torch.cat((kzero, d[k:])), {}

    match = _project(d, w)
    info = {}
    for tag, sl in (("support", slice(None, k)), ("query", slice(k, None))):
        total = d[sl].square().sum()
        info[tag + "_energy"] = float(total)
        info[tag + "_fraction"] = float(match[sl].square().sum() / total.clamp_min(1.e-30))
    yield "parallel", match, info
    yield "orthogonal", d - match, {}
    rng = torch.Generator(device=d.device).manual_seed(seed + 839)
    perm = torch.randperm(d.size(1), generator=rng, device=d.device)
    signs = 2 * torch.randint(2, (d.size(1),), generator=rng, device=d.device) - 1
    yield "rotate", d[:, perm] * signs, {}

    soft = z[:k].softmax(1) @ w - w[y.long()]
    for amount in (25, 50, 100):
        left = (amount / 100) * soft
        yield f"soft{amount}", torch.cat((left, qzero)), {}
        yield f"soft{amount}query", torch.cat((left, d[k:])), {}

    direction = _directions(d, z, order, w)
    yield "dirk", torch.cat((direction[:k], qzero)), {}
    yield "dirq", torch.cat((kzero, direction[k:])), {}
    yield "dirboth", direction, {}


# ---- A single original context per intervention
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    query = x[n:]
    target = torch.cat((x[ids], query))
    model, config = clf.model_.icl_predictor, clf.inference_config_
    if len(probes) or args.encoder != "first":
        raise ValueError("Use the production AMP policy with zero probe slots")

    labels = y[ids][None]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    extra = student._extra(target)
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
    message = student._message(target, k)
    delta = message(h)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    weight = model.y_encoder.weight[:, :c].T
    for name, change, diag in _edits(delta[0], message.scores, message.fold_order, weight, labels[0], seed):
        def forward() -> Tensor:
            a, q = active, h[:, k:]
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                if change is not None:
                    a = (a.float() + change[None, :k]).to(a.dtype)
                    q = (q.float() + change[None, k:]).to(q.dtype)
                return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

        output, cost = ledger.measure(forward)
        yield name, student._correct(query, output, message.scores[k:]), cost, diag


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED)
