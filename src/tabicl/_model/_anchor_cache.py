"""Reusable, single-context selective ICL cache with frozen column summaries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ._selective_cache import storage_bytes
from ._tiled_context import tiled_rows
from .inference_config import InferenceConfig
from .kv_cache import KVCacheEntry
from .learning import ICLearning
from .tabicl import TabICL


def _decode(head: ICLearning, hidden: Tensor, classes: int) -> Tensor:
    if not hidden.size(1):
        return hidden.new_empty(0, classes, dtype=torch.float32)
    if head.norm_first:
        hidden = head.ln(hidden)
    return head.decoder(hidden)[0, :, :classes].float()


@dataclass
class AnchorKV:
    """Frozen inducing summaries and K deep keys and values per layer.

    Both prefill and query expect the same model, inference precision,
    preprocessing, column grouping and feature order on a single device.
    """

    columns: list[Tensor]
    deep: list[KVCacheEntry]
    classes: int
    features: int
    precision: str
    use_amp: tuple[bool, bool, bool]

    @staticmethod
    def _policy(config: InferenceConfig) -> tuple[bool, bool, bool]:
        return config.COL_CONFIG.use_amp, config.ROW_CONFIG.use_amp, config.ICL_CONFIG.use_amp

    @property
    def storage_bytes(self) -> int:
        """Measure all retained storage, including mixture of AMP and FP32."""
        return storage_bytes(self.deep) + sum(t.untyped_storage().nbytes() for t in self.columns)

    @classmethod
    @torch.no_grad()
    def prefill(
        cls,
        model: TabICL,
        x: Tensor,
        y: Tensor,
        config: InferenceConfig,
        classes: int,
        precision: str,
        extra_groups: Tensor | None = None,
        row_message: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[AnchorKV, Tensor]:
        """Update K supports once. Return held-out probe logits without retaining probe keys."""
        if (model.training or x.ndim != 2 or y.ndim != 1 or not 0 < len(y) <= len(x)
                or not 2 <= classes <= model.max_classes):
            raise ValueError("Expected K active labels and K+P encoded feature rows")
        k = len(y)
        columns, deep = [], []
        h = tiled_rows(
            model, x[None], y[None], config, precision, extra_groups=extra_groups, column_cache=columns,
        )
        delta = row_message(h) if row_message is not None else None
        head = model.icl_predictor
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            h = head.prepare_repr_cache(h, y[None])
            if delta is not None:
                h = (h.float() + delta).to(h.dtype)
            for block in head.tf_icl.blocks:
                h, key, value = block(h, train_size=k, need_kv=True)
                if key.size(-2) != k or value.size(-2) != k:
                    raise RuntimeError("Calibration probes must not appear among the keys or values")
                # Release any shared projection buffers containing query rows.
                deep.append(KVCacheEntry(key=key.clone(memory_format=torch.contiguous_format), value=value.clone(memory_format=torch.contiguous_format)))
            logits = _decode(head, h[:, k:], classes)
        return cls(columns, deep, classes, x.size(1), precision, cls._policy(config)), logits

    @torch.no_grad()
    def logits(
        self, model: TabICL, x: Tensor, config: InferenceConfig, extra_groups: Tensor | None = None,
        row_message: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        """Encode only new rows and read the same K real supports for each one."""
        head = model.icl_predictor
        if (model.training or x.ndim != 2 or not len(x) or x.size(1) != self.features
                or self._policy(config) != self.use_amp or len(head.tf_icl.blocks) != len(self.deep)):
            raise ValueError("Use nonempty queries with the same model and precision as prefill")
        h = tiled_rows(
            model, x[None], x.new_empty(1, 0), config, self.precision,
            extra_groups=extra_groups, column_cache=self.columns,
        )
        if row_message is not None:
            h = (h.float() + row_message(h)).to(h.dtype)
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            for block, entry in zip(head.tf_icl.blocks, self.deep):
                h = block(h, cached_kv=entry)
            return _decode(head, h, self.classes)
