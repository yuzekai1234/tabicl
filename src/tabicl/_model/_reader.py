"""Query-conditioned residual reads from a full, shallow row memory.

This reader is independent of the pretrained head. Unlike state transport, it
never represents an inactive row as a deep hidden state. Keys and values are
projected once, at fixed width, from the original support and shared across
read depths. Only active supports and queries traverse TabICL's ICL blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._geometry import FeatureMetric
from ._alignment import align_values
from ._guide import GlobalGuide
from ._transport import _gather
from .kv_cache import KVCacheEntry
from .learning import ICLearning


@dataclass
class ReadMemory:
    """One shallow key/value pair per support, shared by the retrieval layers."""

    full: KVCacheEntry
    active: KVCacheEntry | None
    metric: FeatureMetric | None = None
    guide: GlobalGuide | None = None
    alignment: dict[str, Tensor] = field(default_factory=dict)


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
    geometry : bool
        Combine the learned routing score with a label-free feature kernel.
    scope : {"both", "query", "support"}
        Which hidden states receive the memory update. The query-only variant
        removes the interaction between the K active and N shallow support rows.
    dynamic : bool
        When false, use just the initial embedding to address memory at every
        depth. This is a trained control for hidden-state dependent retrieval.
    guidance : bool
        Modulate retrieval directions by global key-label covariance and the
        difference between complete and active support covariances.
    alignment : bool
        Project the difference of shallow reads through a layer-specific
        ridge fit on the K active trajectories. No deep inactive rows are stored.
    """

    def __init__(
        self,
        dim: int,
        depths: tuple[int, ...],
        heads: int = 4,
        width: int = 32,
        hybrid: bool = False,
        geometry: bool = False,
        scope: str = "both",
        dynamic: bool = True,
        guidance: bool = False,
        alignment: bool = False,
    ):
        super().__init__()
        if not depths or min(depths) < 0 or sorted(set(depths)) != list(depths) or min(heads, width) < 1:
            raise ValueError("Expected increasing retrieval depths and positive dimensions")
        self.config = dict(dim=dim, depths=tuple(depths), heads=heads, width=width)
        if hybrid:
            self.config["hybrid"] = True
        if geometry:
            self.config["geometry"] = True
        if scope not in ("both", "query", "support"):
            raise ValueError("Unknown memory scope")
        self.scope = scope
        self.dynamic = dynamic
        if scope != "both":
            self.config["scope"] = scope
        if not dynamic:
            self.config["dynamic"] = False
        if guidance:
            self.config["guidance"] = True
        if alignment:
            self.config["alignment"] = True
        self.heads, self.width = heads, width
        size = width * heads
        # A tied projection starts close to a cosine kernel on the original representation.
        self.key = nn.Linear(dim, size, bias=False)
        self.value = nn.Linear(dim, size, bias=False)
        self.route = nn.ModuleDict()
        self.output = nn.ModuleDict()
        self.absolute = nn.ModuleDict()
        self.log_scale = nn.ParameterDict()
        self.raw_scale = nn.ParameterDict()
        for i in depths:
            layer = str(i)
            self.route[layer] = nn.Linear(dim, size, bias=False)
            self.output[layer] = nn.Linear(size, dim, bias=False)
            self.log_scale[layer] = nn.Parameter(torch.linspace(6, 48, heads).log())
            if geometry:
                scales = torch.tensor([0.5, 4., 16., 48.]) if heads == 4 else torch.linspace(1., 48., heads)
                self.raw_scale[layer] = nn.Parameter(scales.log())
            nn.init.zeros_(self.route[layer].weight)
            if not dynamic:
                self.route[layer].requires_grad_(False)
            # Identity at initialization, even for very aggressive compression.
            nn.init.zeros_(self.output[layer].weight)
        if hybrid:
            for layer in self.route:
                self.absolute[layer] = nn.Linear(size, dim, bias=False)
                nn.init.zeros_(self.absolute[layer].weight)
        self.label_projection = None
        self.guide_route = nn.ModuleDict()
        if guidance:
            self.label_projection = nn.Linear(dim, size, bias=False)
            for layer in self.route:
                self.guide_route[layer] = nn.Linear(2 * size, size, bias=False)
                nn.init.zeros_(self.guide_route[layer].weight)
        self.deep_value = nn.ModuleDict()
        self.aligned_output = nn.ModuleDict()
        if alignment:
            for layer in self.route:
                self.deep_value[layer] = nn.Linear(dim, size, bias=False)
                self.aligned_output[layer] = nn.Linear(size, dim, bias=False)
                nn.init.zeros_(self.aligned_output[layer].weight)

    def _align(self, layer: str, active: Tensor, memory: ReadMemory) -> None:
        if layer not in self.deep_value:
            return
        if memory.active is None:
            raise ValueError("Alignment requires the matched active memory")
        shallow = memory.active.value[..., :self.width]
        deep = self._heads(self.deep_value[layer](F.layer_norm(active, (active.size(-1),))))
        memory.alignment[layer] = align_values(shallow, deep)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(*x.shape[:2], self.heads, self.width).transpose(1, 2)

    def _project(
        self,
        support: Tensor,
        keys: Tensor,
        ids: Tensor,
        subtract_active: bool,
        raw: Tensor | None = None,
        use_guide: bool = True,
    ) -> tuple[ReadMemory, Tensor]:
        dim = keys.size(-1)
        origin = self.key(F.layer_norm(keys, (dim,)))
        values = self.value(F.layer_norm(support, (dim,)))
        base = self._heads(_gather(origin, ids))
        full = KVCacheEntry(key=F.normalize(self._heads(origin), dim=-1), value=self._heads(values))
        guide = None
        if self.label_projection is not None and use_guide:
            # These are the support label embeddings injected by prepare_repr_cache.
            # Never use values or labels from the query side in the global maps.
            signal = self.label_projection(F.layer_norm(support.float() - keys.float(), (dim,)))
            guide = GlobalGuide.fit(full.key, self._heads(signal), ids)
        active = None
        if subtract_active:
            active = KVCacheEntry(key=F.normalize(base, dim=-1), value=self._heads(_gather(values, ids)))
        metric = None
        if self.raw_scale:
            if raw is None or raw.shape[:2] != support.shape[:2]:
                raise ValueError("This reader requires the preprocessed support features")
            metric = FeatureMetric.fit(raw)
            z = metric.transform(raw)
            chosen = _gather(z, ids)
            base = self._append(base, chosen)
            for entry, extra in ((full, z), (active, chosen)):
                if entry is not None:
                    entry.key = self._append(entry.key, extra)
                    entry.value = F.pad(entry.value, (0, extra.size(-1)))
        return ReadMemory(full, active, metric, guide), base

    def _append(self, hidden: Tensor, raw: Tensor) -> Tensor:
        z = raw.to(hidden.dtype).unsqueeze(1).expand(-1, self.heads, -1, -1)
        return torch.cat((hidden, z), dim=-1)

    def _inject(
        self,
        layer: str,
        h: Tensor,
        base: Tensor,
        memory: ReadMemory,
        use_direction: bool = True,
    ) -> Tensor:
        if layer not in self.route:
            return h
        address = base[..., :self.width]
        if self.dynamic and use_direction:
            address = address + self._heads(self.route[layer](F.layer_norm(h, (h.size(-1),))))
        if memory.guide is not None:
            address = address + memory.guide.project(address, self.guide_route[layer])
        scale = self.log_scale[layer].clamp(max=4.6).exp()[None, :, None, None]
        q = F.normalize(address, dim=-1) * scale.to(base.dtype)
        if layer in self.raw_scale:
            # Concatenation realizes the sum of two dot products in a single
            # attention call. The same feature metric is used in both reads.
            factor = self.raw_scale[layer].clamp(max=5.3).exp()[None, :, None, None]
            q = torch.cat((q, base[..., self.width:] * factor.to(base.dtype)), dim=-1)
        evidence = F.scaled_dot_product_attention(q, memory.full.key, memory.full.value, scale=1.0)
        evidence = evidence[..., :self.width]
        sub = memory.active
        if layer in self.absolute:
            if sub is None:
                raise ValueError("The hybrid reader needs the active reference distribution")
            missing = 1 - sub.key.size(-2) / memory.full.key.size(-2)
            h = h + missing * self.absolute[layer](evidence.transpose(1, 2).flatten(2))
        if sub is not None:
            evidence = evidence - F.scaled_dot_product_attention(q, sub.key, sub.value, scale=1.0)[..., :self.width]
        if layer in memory.alignment:
            with torch.autocast(evidence.device.type, enabled=False):
                shifted = evidence.float() @ memory.alignment[layer]
            h = h + self.aligned_output[layer](shifted.transpose(1, 2).flatten(2))
        return h + self.output[layer](evidence.transpose(1, 2).flatten(2))

    def _query_base(self, query: Tensor, memory: ReadMemory, raw: Tensor | None) -> Tensor:
        base = self._heads(self.key(F.layer_norm(query, (query.size(-1),))))
        if memory.metric is None:
            return base
        if raw is None or raw.shape[:2] != query.shape[:2]:
            raise ValueError("This reader requires preprocessed query features")
        return self._append(base, memory.metric.transform(raw))

    def forward(
        self,
        predictor: ICLearning,
        support: Tensor,
        keys: Tensor,
        query: Tensor,
        ids: Tensor,
        subtract_active: bool = True,
        raw: Tensor | None = None,
        scope: str | None = None,
        use_direction: bool = True,
        use_guide: bool = True,
        use_alignment: bool = True,
        exact_active: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Retrieve using the current active states; never propagate labels from queries.

        Each selected support stays in the same class vocabulary. `subtract_active`
        removes the evidence available from the selected rows themselves, using
        the same query, key geometry and value projection for both reads.

        With an approximate memory, pass exact_active=(support, keys) for
        just the K true states. The two attention means then use the same
        approximate map on every row, while the dynamic read addresses and
        the deep support trajectory start at the unmodified K encodings.
        """
        if self.config["depths"][-1] >= len(predictor.tf_icl.blocks):
            raise ValueError("A retrieval depth exceeds the number of ICL blocks")
        scope = self.scope if scope is None else scope
        if scope not in ("both", "query", "support"):
            raise ValueError("Unknown memory scope")
        k = ids.size(1)
        n = support.size(1)
        memory, active = self._project(
            support, keys, ids, subtract_active, None if raw is None else raw[:, :n], use_guide
        )
        if exact_active is None:
            initial = _gather(support, ids)
        else:
            initial, true_keys = exact_active
            expected = (*ids.shape, support.size(-1))
            if initial.shape != expected or true_keys.shape != expected or self.raw_scale:
                raise ValueError("Expected exact K-row support and key inputs for a non-geometric reader")
            active = self._heads(self.key(F.layer_norm(true_keys, (true_keys.size(-1),))))
        query_base = self._query_base(query, memory, None if raw is None else raw[:, n:])
        base = torch.cat((active, query_base), dim=2) if scope == "both" else None
        h = torch.cat((initial, query), dim=1)
        for i, block in enumerate(predictor.tf_icl.blocks):
            layer = str(i)
            if layer in self.route:
                if use_alignment:
                    self._align(layer, h[:, :k], memory)
                if scope == "query":
                    q = self._inject(layer, h[:, k:], query_base, memory, use_direction)
                    h = torch.cat((h[:, :k], q), dim=1)
                elif scope == "support":
                    updated = self._inject(layer, h[:, :k], active, memory, use_direction)
                    h = torch.cat((updated, h[:, k:]), dim=1)
                else:
                    h = self._inject(layer, h, base, memory, use_direction)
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
        raw: Tensor | None = None,
    ) -> ReaderCache:
        """Cache the active support trajectories without observing any queries."""
        if self.training or predictor.training or self.config["depths"][-1] >= len(predictor.tf_icl.blocks):
            raise ValueError("Expected an eval-mode reader compatible with the predictor")
        memory, base = self._project(support, keys, ids, subtract_active, raw)
        h = _gather(support, ids)
        layers = []
        for i, block in enumerate(predictor.tf_icl.blocks):
            self._align(str(i), h, memory)
            if self.scope != "query":
                h = self._inject(str(i), h, base, memory)
            h, key, value = block(h, need_kv=True)
            # Packed QKV views would otherwise keep Q alive for every layer.
            layers.append(KVCacheEntry(key=key.clone(), value=value.clone()))
        return ReaderCache(memory, layers)

    @torch.no_grad()
    def read_cache(
        self, predictor: ICLearning, query: Tensor, cache: ReaderCache, raw: Tensor | None = None
    ) -> Tensor:
        """Read new independent query rows without recomputing active states."""
        if self.training or predictor.training or len(cache.deep) != len(predictor.tf_icl.blocks):
            raise ValueError("Expected eval mode and a matching cache")
        base = self._query_base(query, cache.memory, raw) if self.scope != "support" else None
        for i, block in enumerate(predictor.tf_icl.blocks):
            if self.scope != "support":
                query = self._inject(str(i), query, base, cache.memory)
            query = block(query, cached_kv=cache.deep[i])
        return predictor.decoder(predictor.ln(query) if predictor.norm_first else query).float()
