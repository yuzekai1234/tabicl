"""Frozen backbone with full shallow feature memory and K expensive support encodings."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._active import cyclic_indices
from ._evidence import VoteIndex
from ._metric import MetricMemory, fit_index
from ._selective import RowMemory, read_context, stratified_indices
from ._selective_cache import storage_bytes
from .inference_config import InferenceConfig
from .kv_cache import TabICLCache
from .tabicl import TabICL


def compact_indices(labels: Tensor, k: int, seed: int, sampling: str, view: int) -> Tensor:
    """Select supports without first computing N transformer encodings."""
    if sampling == "cycle":
        return cyclic_indices(labels.long(), k, seed, view)
    if sampling == "stratified":
        return stratified_indices(labels.long(), k, seed)
    raise ValueError("Compact memory supports only stratified or cyclic selection")


@torch.no_grad()
def compact_logits(
    model: TabICL,
    x: Tensor,
    y: Tensor,
    config: InferenceConfig,
    classes: int,
    ids: Tensor,
    pool: bool,
    metric: str = "angular",
    seed: int = 0,
    view: int = 0,
) -> Tensor:
    """Cold path. All N raw feature rows remain available to the nearest-neighbor read."""
    n = len(y)
    smaller = torch.cat((x[ids], x[n:]))
    m = RowMemory.encode(model, smaller, y[ids], config, classes)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        out = read_context(model.icl_predictor, m.support[None], m.query[None], classes)[0]
    if pool:
        votes = fit_index(x[:n], y, classes, metric, seed, view).lookup(x[n:])
        out = votes.combine(out, "pool")
    return out


@dataclass
class CompactCache:
    """One ordinary TabICL cache on active rows and optional raw feature memory."""

    active: TabICLCache
    votes: VoteIndex | MetricMemory | None

    @property
    def storage_bytes(self) -> int:
        """Return retained tensor storage, including the complete local index."""
        entries = [*self.active.col_cache.kv.values(), *self.active.icl_cache.kv.values()]
        size = storage_bytes(entries, self.active.row_repr)
        if self.votes is not None:
            size += sum(v.untyped_storage().nbytes() for v in vars(self.votes).values() if isinstance(v, Tensor))
        return size

    @classmethod
    @torch.no_grad()
    def prefill(
        cls,
        model: TabICL,
        x: Tensor,
        y: Tensor,
        config: InferenceConfig,
        classes: int,
        ids: Tensor,
        pool: bool,
        metric: str = "angular",
        seed: int = 0,
        view: int = 0,
    ) -> CompactCache:
        """Encode the selected support rows while retaining the full class vocabulary."""
        if model.training or model.has_cache:
            raise ValueError("Expected a private eval-mode model without an attached cache")
        try:
            model.forward_with_cache(
                X_train=x[ids][None], y_train=y[ids][None], store_cache=True, inference_config=config,
            )
            active = model._cache
            # K may be smaller than the number of original classes.
            active.num_classes = classes
        finally:
            model.clear_cache()
        return cls(active, fit_index(x, y, classes, metric, seed, view) if pool else None)

    @torch.no_grad()
    def logits(self, model: TabICL, x: Tensor, config: InferenceConfig) -> Tensor:
        """Apply the cached model without retaining a view on the shared backbone."""
        if model.training or model.has_cache:
            raise ValueError("Expected a private eval-mode model without an attached cache")
        try:
            out = model.forward_with_cache(
                X_test=x[None], cache=self.active, return_logits=True, inference_config=config,
            )[0].float().to(x.device)
        finally:
            model.clear_cache()
        return self.votes.lookup(x).combine(out, "pool") if self.votes is not None else out
