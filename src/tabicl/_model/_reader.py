"""Query-conditioned residual reads from a full, shallow row memory.

This reader is independent of the pretrained head. Unlike state transport, it
never represents an inactive row as a deep hidden state. Keys and values are
projected once, at fixed width, from the original support and shared across
read depths. Only active supports and queries traverse TabICL's ICL blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._transport import _gather
from .kv_cache import KVCacheEntry
from .learning import ICLearning


@dataclass
class ReadMemory:
    """One shallow key/value pair per support, shared by the retrieval layers."""

    full: KVCacheEntry
    active: KVCacheEntry | None


@dataclass
class ReaderCache:
    """Support-only keys and values. Deep entries contain just the K active rows."""

    memory: ReadMemory
    deep: list[KVCacheEntry]


class ResidualReader(nn.Module):
    """Read the difference between all-row and active-only evidence.

    Parameters
    ----------
    dim : int
        Width of each row state.
    depths : sequence of int
        Zero-based blocks before which to inject evidence. Must be nonempty.
    heads, width : int
        Number of memory heads, and channels per head, shared by all depths.
    hybrid : bool
        Add a separately learned full-memory term weighted by the inactive fraction.
    """

    def __init__(
        self, dim: int, depths: tuple[int, ...], heads: int = 4, width: int = 32, hybrid: bool = False
    ):
        super().__init__()
        if not depths or min(depths) < 0 or sorted(set(depths)) != list(depths) or min(heads, width) < 1:
            raise ValueError("Expected increasing retrieval depths and positive dimensions")
        self.config = dict(dim=dim, depths=tuple(depths), heads=heads, width=width)
        if hybrid:
            self.config["hybrid"] = True
        self.heads, self.width = heads, width
        size = width * heads
        # A tied projection starts close to a cosine kernel on the original representation.
        self.key = nn.Linear(dim, size, bias=False)
        self.value = nn.Linear(dim, size, bias=False)
        self.route = nn.ModuleDict()
        self.output = nn.ModuleDict()
        self.absolute = nn.ModuleDict()
        self.log_scale = nn.ParameterDict()
        for i in depths:
            layer = str(i)
            self.route[layer] = nn.Linear(dim, size, bias=False)
            self.output[layer] = nn.Linear(size, dim, bias=False)
            self.log_scale[layer] = nn.Parameter(torch.linspace(6, 48, heads).log())
            nn.init.zeros_(self.route[layer].weight)
            # Identity at initialization, even for very aggressive compression.
            nn.init.zeros_(self.output[layer].weight)
        if hybrid:
            for layer in self.route:
                self.absolute[layer] = nn.Linear(size, dim, bias=False)
                nn.init.zeros_(self.absolute[layer].weight)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(*x.shape[:2], self.heads, self.width).transpose(1, 2)

    def _project(
        self, support: Tensor, keys: Tensor, ids: Tensor, subtract_active: bool
    ) -> tuple[ReadMemory, Tensor]:
        dim = keys.size(-1)
        origin = self.key(F.layer_norm(keys, (dim,)))
        values = self.value(F.layer_norm(support, (dim,)))
        base = self._heads(_gather(origin, ids))
        full = KVCacheEntry(key=F.normalize(self._heads(origin), dim=-1), value=self._heads(values))
        active = None
        if subtract_active:
            active = KVCacheEntry(key=F.normalize(base, dim=-1), value=self._heads(_gather(values, ids)))
        return ReadMemory(full, active), base

    def _inject(self, layer: str, h: Tensor, base: Tensor, memory: ReadMemory) -> Tensor:
        if layer not in self.route:
            return h
        direction = self._heads(self.route[layer](F.layer_norm(h, (h.size(-1),))))
        scale = self.log_scale[layer].clamp(max=4.6).exp()[None, :, None, None]
        q = F.normalize(base + direction, dim=-1) * scale.to(base.dtype)
        evidence = F.scaled_dot_product_attention(q, memory.full.key, memory.full.value, scale=1.0)
        sub = memory.active
        if layer in self.absolute:
            if sub is None:
                raise ValueError("The hybrid reader needs the active reference distribution")
            missing = 1 - sub.key.size(-2) / memory.full.key.size(-2)
            h = h + missing * self.absolute[layer](evidence.transpose(1, 2).flatten(2))
        if sub is not None:
            evidence = evidence - F.scaled_dot_product_attention(q, sub.key, sub.value, scale=1.0)
        return h + self.output[layer](evidence.transpose(1, 2).flatten(2))

    def _query_base(self, query: Tensor) -> Tensor:
        return self._heads(self.key(F.layer_norm(query, (query.size(-1),))))

    def forward(
        self,
        predictor: ICLearning,
        support: Tensor,
        keys: Tensor,
        query: Tensor,
        ids: Tensor,
        subtract_active: bool = True,
    ) -> Tensor:
        """Retrieve using the current active states; never propagate labels from queries.

        Each selected support stays in the same class vocabulary. `subtract_active`
        removes the evidence available from the selected rows themselves, using
        the same query, key geometry and value projection for both reads.
        """
        if self.config["depths"][-1] >= len(predictor.tf_icl.blocks):
            raise ValueError("A retrieval depth exceeds the number of ICL blocks")
        k = ids.size(1)
        memory, active = self._project(support, keys, ids, subtract_active)
        base = torch.cat((active, self._query_base(query)), dim=2)
        h = torch.cat((_gather(support, ids), query), dim=1)
        for i, block in enumerate(predictor.tf_icl.blocks):
            h = self._inject(str(i), h, base, memory)
            h = block(h, train_size=k)
        q = h[:, k:]
        return predictor.decoder(predictor.ln(q) if predictor.norm_first else q).float()

    @torch.no_grad()
    def prefill(
        self,
        predictor: ICLearning,
        support: Tensor,
        keys: Tensor,
        ids: Tensor,
        subtract_active: bool = True,
    ) -> ReaderCache:
        """Cache the active support trajectories without observing any queries."""
        if self.training or predictor.training or self.config["depths"][-1] >= len(predictor.tf_icl.blocks):
            raise ValueError("Expected an eval-mode reader compatible with the predictor")
        memory, base = self._project(support, keys, ids, subtract_active)
        h = _gather(support, ids)
        layers = []
        for i, block in enumerate(predictor.tf_icl.blocks):
            h = self._inject(str(i), h, base, memory)
            h, key, value = block(h, need_kv=True)
            # Packed QKV views would otherwise keep Q alive for every layer.
            layers.append(KVCacheEntry(key=key.clone(), value=value.clone()))
        return ReaderCache(memory, layers)

    @torch.no_grad()
    def read_cache(self, predictor: ICLearning, query: Tensor, cache: ReaderCache) -> Tensor:
        """Read new independent query rows without recomputing active states."""
        if self.training or predictor.training or len(cache.deep) != len(predictor.tf_icl.blocks):
            raise ValueError("Expected eval mode and a matching cache")
        base = self._query_base(query)
        for i, block in enumerate(predictor.tf_icl.blocks):
            query = self._inject(str(i), query, base, cache.memory)
            query = block(query, cached_kv=cache.deep[i])
        return predictor.decoder(predictor.ln(query) if predictor.norm_first else query).float()
