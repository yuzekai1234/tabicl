"""Selective classification on frozen TabICL row representations.

Support rows have two roles. The label-aware encoder reads the whole table and
provides retrieval keys. A smaller context carries additional ICL label embeddings.
No operation here receives query labels. Research API, one table/view at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .learning import ICLearning
from ._reader import ResidualReader
from .tabicl import TabICL


@dataclass
class RowMemory:
    """Full support keys, labeled ICL inputs and unlabeled queries for one view.

    Parameters
    ----------
    keys : Tensor of shape (N, D)
        Encoder output before the second label injection.
    support : Tensor of shape (N, D)
        ICL inputs, with the second label embedding already added.
    query : Tensor of shape (Q, D)
        Unlabeled row embeddings.
    labels : Tensor of shape (N,)
        Contiguous class indices in the view's label order.
    n_classes : int
        Width of the original class vocabulary. Never infer it from neighbors.
    """

    keys: Tensor
    support: Tensor
    query: Tensor
    labels: Tensor
    n_classes: int
    query_keys: Tensor | None = None
    raw: Tensor | None = None
    probe_ids: Tensor | None = None
    probe_keys: Tensor | None = None

    @classmethod
    def encode(
        cls,
        model: TabICL,
        x: Tensor,
        y: Tensor,
        config,
        n_classes: int,
        query_keys: bool = False,
        probe_ids: Tensor | None = None,
    ) -> RowMemory:
        """Encode support then queries with training-only column attention."""
        if model.training or x.ndim != 2 or y.ndim != 1 or not 0 < len(y) < len(x):
            raise ValueError("Expected an eval model and one nonempty support/query table.")
        if not 2 <= n_classes <= model.max_classes:
            raise ValueError("Selective classification requires a native 2..max_classes task.")
        # A duplicate of each support row on the *query* side keeps the global
        # target-aware column summary, without directly embedding its own label.
        # Appending it after the real queries leaves all KV inputs unchanged.
        if probe_ids is not None and (probe_ids.numel() == 0 or probe_ids.min() < 0 or probe_ids.max() >= len(y)):
            raise ValueError("Probes must index support rows only")
        inputs = x
        if query_keys:
            inputs = torch.cat((x, x[:len(y)]))
        elif probe_ids is not None:
            inputs = torch.cat((x, x[probe_ids]))
        columns = model.col_embedder(
            inputs[None], y_train=y[None], embed_with_test=False, mgr_config=config.COL_CONFIG
        )
        # The crossed precision audit also tests an AMP column module
        # followed by a full-precision row block. A single-batch inference
        # manager can return a half tensor directly, unlike the tiled path.
        if config.COL_CONFIG.use_amp and not config.ROW_CONFIG.use_amp:
            columns = columns.float()
        rows = model.row_interactor(columns, mgr_config=config.ROW_CONFIG)[0].to(x.device)
        keys, query = rows[: len(y)], rows[len(y) : len(x)]
        # Match the ICL manager's autocast during label projection as well as attention.
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            support = model.icl_predictor.prepare_repr_cache(keys.clone()[None], y[None])[0]
        extra = rows[len(x):]
        return cls(keys, support, query, y.long(), n_classes, extra if query_keys else None, x, probe_ids,
                   extra if not query_keys and probe_ids is not None else None)


def stratified_indices(labels: Tensor, k: int, seed: int) -> Tensor:
    """Sample without replacement in proportion to class counts, keeping all classes if possible."""
    if not 1 <= k <= len(labels):
        raise ValueError("Require 1 <= k <= support size.")
    y = labels.cpu().numpy()
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(y, return_counts=True)
    quota = k * counts / len(y)
    take = np.maximum(int(k >= len(unique)), np.floor(quota).astype(int))
    while take.sum() > k:
        take[np.argmax(np.where(take > 1, take - quota, -np.inf))] -= 1
    while take.sum() < k:
        take[np.argmax(np.where(take < counts, quota - take, -np.inf))] += 1
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), size=t, replace=False) for c, t in zip(unique, take)])
    return torch.as_tensor(np.sort(rows), device=labels.device)


def read_context(predictor: ICLearning, support: Tensor, query: Tensor, n_classes: int) -> Tensor:
    """Return raw query logits for a batch of equally sized contexts with labels already injected."""
    k = support.shape[1]
    logits = predictor._icl_predictions_repr_cache(torch.cat((support, query), dim=1), k)
    return logits[:, k:, :n_classes].float()


def read_neighbors(
    predictor: ICLearning,
    memory: RowMemory,
    indices: Tensor,
    batch_tokens: int,
) -> Tensor:
    """Read per-query contexts, limiting replicated tokens in a single forward pass."""
    k = indices.size(1)
    batch = max(1, batch_tokens // (k + 1))
    parts = []
    for ids, q in zip(indices.split(batch), memory.query.split(batch)):
        outputs = read_context(predictor, memory.support[ids], q[:, None, :], memory.n_classes)
        parts.append(outputs[:, 0])
    return torch.cat(parts)


def cosine_neighbors(keys: Tensor, query: Tensor, k: int, anchors: Tensor | None = None) -> Tensor:
    """Retrieve per-query neighbors without materializing unbounded Q × N scores."""
    with torch.autocast(device_type=keys.device.type, enabled=False):
        targets = F.normalize(keys.float(), dim=-1).T
        chunk = max(1, 2**23 // len(keys))
        parts = []
        for q in query.split(chunk):
            similarities = F.normalize(q.float(), dim=-1) @ targets
            if anchors is not None:
                # Include each anchor once. Remaining slots are nearest non-anchors.
                similarities[:, anchors] = torch.inf
            parts.append(similarities.topk(k, sorted=False).indices)
        return torch.cat(parts)


def attention_neighbors(
    predictor: ICLearning,
    keys: Tensor,
    query: Tensor,
    k: int,
    anchors: Tensor | None = None,
) -> Tensor:
    """Rank by mean first-layer attention using the frozen, full-length QASSMax queries."""
    block = predictor.tf_icl.blocks[0]
    attention = block.attn
    d, heads = attention.embed_dim, attention.num_heads
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = query.float()
        s = keys.float()
        if block.norm_first:
            q, s = block.norm1(q), block.norm1(s)
        weight, bias = attention.in_proj_weight, attention.in_proj_bias
        q = F.linear(q, weight[:d], bias[:d]).view(-1, heads, d // heads).transpose(0, 1)
        s = F.linear(s, weight[d:2*d], bias[d:2*d]).view(-1, heads, d // heads).permute(1, 2, 0)
        if attention.ssmax_layer is not None:
            q = attention.ssmax_layer(q[None], len(keys))[0]
        result = []
        for chunk in q.split(max(1, 2**23 // (heads * len(keys))), dim=1):
            mass = (chunk @ s / (d // heads) ** 0.5).softmax(-1).mean(0)
            if anchors is not None:
                mass[:, anchors] = torch.inf
            result.append(mass.topk(k, sorted=False).indices)
        return torch.cat(result)


def read_with_landmarks(
    predictor: ICLearning,
    memory: RowMemory,
    anchors: Tensor,
    rotate: bool = False,
) -> Tensor:
    """Update each support once through a shared bank. Every query reads the complete row memory.

    Cost is O(L N (K+Q)). This control isolates support approximation from
    query retrieval and does not claim to reduce the NQ term.
    """
    h = memory.support[None]
    q = memory.query[None]
    blocks = predictor.tf_icl.blocks
    for i, block in enumerate(blocks):
        q = block(q, k=h, v=h)
        if i + 1 < len(blocks):
            ids = (anchors + i * len(anchors)) % len(memory.keys) if rotate else anchors
            bank = h[:, ids]
            h = block(h, k=bank, v=bank)
    if predictor.norm_first:
        q = predictor.ln(q)
    return predictor.decoder(q)[0, :, :memory.n_classes].float()


def predict_rows(
    predictor: ICLearning,
    memory: RowMemory,
    method: str,
    k: int,
    seed: int,
    batch_tokens: int = 32768,
    reader: ResidualReader | None = None,
    view: int = 0,
    cycle_seed: int | None = None,
) -> Tensor:
    """Dispatch matched full, shared and query-dependent contexts for one encoder view."""
    if k < 1 or batch_tokens < 1:
        raise ValueError("k and batch_tokens must be positive.")
    if method == "full" or k >= len(memory.support):
        return read_context(predictor, memory.support[None], memory.query[None], memory.n_classes)[0]
    if method == "shared":
        idx = stratified_indices(memory.labels, k, seed)
        return read_context(predictor, memory.support[idx][None], memory.query[None], memory.n_classes)[0]
    if method in ("cycle", "reader_cycle", "reader_cycle_pool"):
        from ._active import cyclic_indices
        from ._evidence import evidence_logits

        idx = cyclic_indices(memory.labels, k, seed if cycle_seed is None else cycle_seed, view)
        if method == "cycle":
            return read_context(predictor, memory.support[idx][None], memory.query[None], memory.n_classes)[0]
        if reader is None:
            raise ValueError("Expected a fitted reader")
        if method.endswith("_pool"):
            return evidence_logits(predictor, reader, memory, k, seed, "pool", ids=idx)
        return reader(
            predictor, memory.support[None], memory.keys[None], memory.query[None], idx[None],
            raw=None if memory.raw is None else memory.raw[None],
        )[0, :, :memory.n_classes]
    if method in ("shared_vote", "shared_pool", "reader_vote", "reader_pool"):
        from ._evidence import evidence_logits

        base, mode = method.split("_")
        if base == "reader" and reader is None:
            raise ValueError("Expected a fitted reader")
        return evidence_logits(predictor, reader if base == "reader" else None, memory, k, seed, mode)
    if method.startswith(("active_", "reader_")):
        if method in ("reader_all", "reader_delta", "reader_hybrid", "reader_geometry",
                      "reader_query", "reader_support", "reader_static", "reader_unguided", "reader_unaligned"):
            ids = stratified_indices(memory.labels, k, seed)
        else:
            from ._active import choose_active

            geometry = memory.keys
            if method.startswith("reader_learned_"):
                if reader is None:
                    raise ValueError("Learned geometry requires a fitted reader")
                geometry = reader.key(F.layer_norm(geometry, (geometry.size(-1),)))
            ids = choose_active(geometry, memory.labels, k, seed, method.split("_")[-1])
        if method.startswith("active_"):
            return read_context(predictor, memory.support[ids][None], memory.query[None], memory.n_classes)[0]
        if reader is None:
            raise ValueError("Missing learned residual reader")
        out = reader(
            predictor, memory.support[None], memory.keys[None], memory.query[None], ids[None],
            method != "reader_all", raw=None if memory.raw is None else memory.raw[None],
            scope={"reader_query": "query", "reader_support": "support"}.get(method),
            use_direction=method != "reader_static",
            use_guide=method != "reader_unguided",
            use_alignment=method != "reader_unaligned",
        )
        return out[0, :, :memory.n_classes]
    if method.startswith("prefix"):
        from ._prefix import prefix_logits

        idx = stratified_indices(memory.labels, k, seed)
        depth = int(method.removeprefix("prefix"))
        pred = prefix_logits(predictor, memory.support[None], memory.query[None], idx[None], depth)
        return pred[0, :, :memory.n_classes]
    if method.startswith("transfer_"):
        from ._transport import transport_logits

        _, mode, start = method.split("_")
        ids = stratified_indices(memory.labels, k, seed)
        pred = transport_logits(
            predictor, memory.support[None], memory.query[None], memory.keys[None],
            memory.labels[None], ids[None], mode, int(start),
        )
        return pred[0, :, :memory.n_classes]
    if method in ("landmarks", "rotate"):
        idx = stratified_indices(memory.labels, k, seed)
        return read_with_landmarks(predictor, memory, idx, rotate=method == "rotate")
    if method in ("panel", "shuffle", "local_panel", "hybrid_panel"):
        from ._panels import panel_logits

        logits = panel_logits(
            predictor, memory.support[None], memory.query[None], k, seed, method, memory.keys[None]
        )
        return logits[0, :, :memory.n_classes]
    geometry, _, variant = method.partition("_")
    if geometry not in ("base", "dual", "cal", "raw", "center"):
        geometry, variant = "base", method
    if variant in ("pages", "pages_mixed", "blend", "blend_global", "blend_wide"):
        from ._pages import Pages, read_mixture, read_pages
        from ._routing import routing_pair

        keys, query = routing_pair(memory, geometry)
        mixed = method.endswith("mixed") or "blend" in method
        pages = Pages.build(keys, memory.labels, k, seed, k // 4 if mixed else 0)
        if "blend" in method:
            return read_mixture(
                predictor, memory, pages, keys, batch_tokens, 4 if method.endswith("wide") else 2,
                0.25 if method.endswith("global") else 0.0, seed, route_query=query,
            )
        route = pages.route(keys, query)
        return read_pages(predictor, memory, pages, route, batch_tokens)
    if method in ("attn", "attn_mixed"):
        anchors = stratified_indices(memory.labels, max(1, k // 4), seed) if method.endswith("mixed") else None
        idx = attention_neighbors(predictor, memory.support, memory.query, k, anchors)
        return read_neighbors(predictor, memory, idx, batch_tokens)
    if method in ("cosine", "baked", "dual", "mixed", "dual_mixed"):
        keys = memory.keys
        if method == "baked":
            keys = memory.support
        if method.startswith("dual"):
            if memory.query_keys is None:
                raise ValueError("Missing query-side support keys")
            keys = memory.query_keys
        anchors = None
        if method.endswith("mixed"):
            anchors = stratified_indices(memory.labels, max(1, k // 4), seed)
        idx = cosine_neighbors(keys, memory.query, k, anchors)
        return read_neighbors(predictor, memory, idx, batch_tokens)
    raise ValueError(f"Unknown method {method!r}")
