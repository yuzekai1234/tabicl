"""Experiment with cross-region query updates in an otherwise frozen ICL stack.

Keep support computation block diagonal. A query can share its state across
contexts, or perform one joint attention over the concatenation of their
keys and values. No update can flow from one query to another. This module
evaluates paired ablations and deliberately reuses support projections.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._partition import Partition
from ._tiled_context import tiled_rows
from .inference_config import InferenceConfig
from .kv_cache import KVCacheEntry
from .learning import ICLearning
from .tabicl import TabICL


# ---- Cross-region communication
MESSAGES = (
    "independent", "sync_input", "sync_early", "sync_middle", "sync_late", "sync_all", "sync_partial",
    "sync_final", "joint_early", "joint_late", "joint_all",
)


def _mix(q: Tensor, weights: Tensor) -> Tensor:
    return (q.float() * weights.T[..., None]).sum(0, keepdim=True).to(q.dtype)


def _unite(keys: Tensor) -> Tensor:
    """Concatenate only the context and key axes in G x H x K x D."""
    g, h, k, d = keys.shape
    return keys.transpose(0, 1).reshape(1, h, g * k, d)


def _read(name: str, i: int, depth: int) -> tuple[float, bool]:
    """Choose a synchronization strength before the i-th ICL attention block."""
    portion = 3 * i // depth
    if name == "sync_partial":
        return 0.25, False
    if name == "sync_input":
        return float(i == 0), False
    if name in ("independent", "sync_final"):
        return 0., False
    source, when = name.split("_")
    active = when == "all" or when == ("early", "middle", "late")[portion]
    return float(active), active and source == "joint"


@torch.no_grad()
def message_logits(
    predictor: ICLearning,
    support: Tensor,
    queries: Tensor,
    weights: Tensor,
    classes: int,
    variants: tuple[str, ...] = MESSAGES,
) -> dict[str, Tensor]:
    """Return one set of raw query logits for each controlled variant.

    Parameters
    ----------
    support : Tensor of shape (groups, k, dim)
        Deep inputs after the second label projection.
    queries : Tensor of shape (groups, queries, dim)
        Local initial states for the same query rows.
    weights : Tensor of shape (queries, groups)
        Fixed, precomputed routing probabilities. Joint reads use all
        deep supports, even when the router assigns some zero mass.
    """
    if (not variants or not set(variants).issubset(MESSAGES) or len(variants) != len(set(variants))
            or support.ndim != 3 or queries.ndim != 3 or not queries.size(1) or not support.size(1)
            or support.shape[::2] != queries.shape[::2] or weights.shape != queries.shape[:2][::-1]
            or not 2 <= classes <= predictor.max_classes or predictor.training or predictor.tf_icl.rope is not None):
        raise ValueError("Expected distinct message variants and aligned support and query inputs")
    g, q = queries.shape[:2]
    streams = dict.fromkeys(variants, queries)
    blocks = predictor.tf_icl.blocks
    for i, block in enumerate(blocks):
        support, key, value = block(q=support, need_kv=True)
        local, joint = {}, {}
        for name, state in streams.items():
            strength, global_attention = _read(name, i, len(blocks))
            if global_attention:
                joint[name] = _mix(state, weights)
            elif strength == 1.:
                local[name] = _mix(state, weights).expand(g, -1, -1)
            elif strength > 0.:
                local[name] = state.lerp(_mix(state, weights), strength)
            else:
                local[name] = state
        streams = {}
        # Query position is not used in this classifier. Concatenating
        # alternatives never exposes them as keys to each other.
        for active in (local, joint):
            if not active:
                continue
            cache = (KVCacheEntry(_unite(key), _unite(value)) if active is joint else KVCacheEntry(key, value))
            output = block(q=torch.cat(list(active.values()), dim=1), cached_kv=cache)
            streams.update({name: state.expand(g, -1, -1) for name, state in zip(active, output.split(q, dim=1))})
    result = {}
    for name, state in streams.items():
        if name == "sync_final":
            state = _mix(state, weights).expand(g, -1, -1)
        if predictor.norm_first:
            state = predictor.ln(state)
        result[name] = _mix(predictor.decoder(state)[..., :classes].float(), weights)[0]
    return result


# ---- Paired inference for development screens
@torch.no_grad()
def message_candidates(
    model: TabICL,
    config: InferenceConfig,
    x: Tensor,
    y: Tensor,
    plan: Partition,
    weights: Tensor,
    classes: int,
    variants: tuple[str, ...] = MESSAGES,
) -> dict[str, Tensor]:
    """Evaluate identical local support and query embeddings across all variants."""
    k = plan.ids.size(1)
    rows = torch.cat([
        tiled_rows(model, torch.cat((x[ids], x[len(y):]))[None], y[ids][None], config, "fp32")
        for ids in plan.ids
    ])
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        predictor = model.icl_predictor
        supports = predictor.prepare_repr_cache(rows[:, :k].clone(), y[plan.ids])
        return message_logits(predictor, supports, rows[:, k:], weights, classes, variants)
