"""Single-view inference with cached column statistics, active states and residual memory."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._reader import ReaderCache, ResidualReader
from ._active import choose_active, cyclic_indices
from ._evidence import VoteIndex
from ._metric import MetricMemory, fit_index
from ._selective import stratified_indices
from .inference_config import InferenceConfig
from .kv_cache import KVCache, KVCacheEntry
from .tabicl import TabICL


@dataclass
class SelectiveCache:
    """Support-only state for one classification view on one device.

    Use the exact same eval-mode model, reader, precision, preprocessing and
    feature order for prefill and query. No state is attached to the dense model.
    """

    columns: KVCache
    rows: ReaderCache
    n_classes: int
    n_features: int
    use_amp: bool
    votes: VoteIndex | MetricMemory | None = None

    @property
    def storage_bytes(self) -> int:
        """Report unique retained tensor storage, including any padding in tensor views."""
        entries = [*self.columns.kv.values(), *self.rows.deep, self.rows.memory.full, self.rows.memory.active]
        used = storage_bytes(entries)
        used += sum(m.untyped_storage().nbytes() for m in self.rows.memory.alignment.values())
        metric = self.rows.memory.metric
        if metric is not None:
            used += sum(v.untyped_storage().nbytes() for v in vars(metric).values() if isinstance(v, Tensor))
        guide = self.rows.memory.guide
        if guide is not None:
            used += sum(v.untyped_storage().nbytes() for v in (guide.complete, guide.missing))
        if self.votes is not None:
            used += sum(v.untyped_storage().nbytes() for v in vars(self.votes).values() if isinstance(v, Tensor))
        return used

    @classmethod
    @torch.no_grad()
    def prefill(
        cls,
        model: TabICL,
        reader: ResidualReader,
        x: Tensor,
        y: Tensor,
        config: InferenceConfig,
        k: int,
        seed: int,
        subtract_active: bool = True,
        sampling: str = "stratified",
        view: int = 0,
        pool: bool = False,
        metric: str = "angular",
    ) -> SelectiveCache:
        """Encode every labeled support, then cache K deep keys and values per layer."""
        if model.training or x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
            raise ValueError("Expected a single labeled support table and an eval model")
        classes = y.unique()
        count = len(classes)
        if not 2 <= count <= model.max_classes or not torch.equal(classes, torch.arange(count, device=y.device)):
            raise ValueError("Use contiguous native class IDs starting at zero")
        columns = KVCache()
        hidden = model.col_embedder.forward_with_cache(
            x[None], columns, y_train=y.float()[None], store_cache=True, mgr_config=config.COL_CONFIG
        )
        keys = model.row_interactor(hidden, mgr_config=config.ROW_CONFIG).to(x.device)
        if sampling == "stratified":
            ids = stratified_indices(y.long(), min(k, len(y)), seed)
        elif sampling == "cycle":
            ids = cyclic_indices(y.long(), min(k, len(y)), seed, view)
        else:
            ids = choose_active(keys[0], y.long(), min(k, len(y)), seed, sampling)
        amp = config.ICL_CONFIG.use_amp
        with torch.autocast(x.device.type, enabled=amp):
            support = model.icl_predictor.prepare_repr_cache(keys.clone(), y[None])
            rows = reader.prefill(model.icl_predictor, support, keys, ids[None], subtract_active, raw=x[None])
        votes = fit_index(x, y, count, metric, seed, view) if pool else None
        return cls(columns, rows, count, x.size(1), amp, votes)

    @torch.no_grad()
    def logits(self, model: TabICL, reader: ResidualReader, x: Tensor, config: InferenceConfig) -> Tensor:
        """Return uncalibrated logits for new, preprocessed feature rows, never query labels."""
        if model.training or x.ndim != 2 or x.size(1) != self.n_features or not x.size(0):
            raise ValueError("Expected nonempty, compatible preprocessed query rows")
        if config.ICL_CONFIG.use_amp != self.use_amp:
            raise ValueError("Use the same precision as prefill")
        hidden = model.col_embedder.forward_with_cache(
            x[None], self.columns, use_cache=True, store_cache=False, mgr_config=config.COL_CONFIG
        )
        query = model.row_interactor(hidden, mgr_config=config.ROW_CONFIG).to(x.device)
        with torch.autocast(x.device.type, enabled=self.use_amp):
            out = reader.read_cache(model.icl_predictor, query, self.rows, raw=x[None])
        out = out[0, :, :self.n_classes]
        if self.votes is not None:
            out = self.votes.lookup(x).combine(out, "pool")
        return out


def storage_bytes(entries: list[KVCacheEntry | None], extra: Tensor | None = None) -> int:
    """Count retained tensor storage once, including allocations backing multiple views."""
    tensors = [v for entry in entries if entry is not None for v in (entry.key, entry.value)]
    if extra is not None:
        tensors.append(extra)
    sizes = {}
    for x in tensors:
        storage = x.untyped_storage()
        sizes[x.device, storage.data_ptr()] = storage.nbytes()
    return sum(sizes.values())
