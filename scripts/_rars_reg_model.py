"""Single- and multi-view frozen regression inference on A800.

Imported by compare_rars_regression.py. Example parity test:
    PYTHONPATH=src:.:scripts python -m pytest -q tests/test_rars_regression.py

The support is always the actual sample. Refitting the feature and target
scalers on just that sample makes truncation a literal subset prediction.
Every execution is checked against the independent matrix shape formula.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import Tensor

from _rars_reg_data import CHECKPOINT, CHECKSUM, Table, file_hash
from _selective_neural_flops import NeuralSpec, ShapeTrace
from tabicl import InferenceConfig
from tabicl._model._selective import cosine_neighbors
from tabicl._model._tiled_context import tiled_rows
from tabicl._model.quantile_dist import enforce_monotonicity
from tabicl._model.tabicl import TabICL
from tabicl._sklearn.preprocessing import EnsembleGenerator, TransformToNumerical


# ---- The same ordered subset is supplied to all quarter-budget arms
def select_rows(y: np.ndarray, k: int, seed: int, rule: str = "strata") -> np.ndarray:
    """Draw without replacement, breaking ties before forming target strata."""
    if y.ndim != 1 or not 1 <= k <= len(y) or not np.isfinite(y).all():
        raise ValueError("Invalid target or budget")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    if rule == "strata":
        ordered = perm[np.argsort(y[perm], kind="stable")]
        edges = np.arange(k + 1, dtype=np.int64) * len(y) // k
        ids = ordered[rng.integers(edges[:-1], edges[1:])]
    elif rule == "uniform":
        ids = perm[:k]
    else:
        raise ValueError(rule)
    return np.sort(ids)


@dataclass
class View:
    """One transformed concatenation of real training rows and unlabeled queries."""

    x: Tensor
    y: Tensor
    mean: float
    scale: float

    def restore(self, values: Tensor) -> np.ndarray:
        """Restore original target units."""
        return values.double().cpu().numpy() * self.scale + self.mean


def views(
    table: Table,
    ids: np.ndarray,
    count: int = 1,
    probes: np.ndarray | None = None,
    device: str = "cuda",
) -> Iterator[View]:
    """Use the estimator's original preprocessing, fitting on the deep subset only."""
    if count < 1 or len(ids) != len(np.unique(ids)) or ids.min() < 0 or ids.max() >= len(table.y):
        raise ValueError("Invalid ensemble size or duplicate/out-of-range row")
    query = table.query
    if probes is not None and len(probes):
        if len(np.intersect1d(ids, probes)) or probes.min() < 0 or probes.max() >= len(table.y):
            raise ValueError("Probes must be omitted training rows")
        query = pd.concat((table.x.iloc[probes], query), ignore_index=True)
    encoder = TransformToNumerical()
    support = encoder.fit_transform(table.x.iloc[ids])
    q = encoder.transform(query)
    scaler = StandardScaler()
    y = scaler.fit_transform(table.y[ids, None].astype(np.float32)).ravel()
    generator = EnsembleGenerator(classification=False, n_estimators=count, norm_methods=["none", "power"],
                                  feat_shuffle_method="latin", random_state=42)
    batches = generator.fit(support, y).transform(q)
    # Native Latin squares expose at most d permutations. The public
    # regressor uses all available combinations, without padding by copies.
    actual = sum(len(x) for x, _ in batches.values())
    expected = min(count, 2 * generator.n_features_in_) if generator.n_features_in_ <= 4000 else count
    if actual != expected or not actual:
        raise ValueError(f"Unexpected view count {actual}, expected {expected}")
    for key in sorted(batches):
        for x, labels in zip(*batches[key], strict=True):
            if not np.isfinite(x).all() or not np.isfinite(labels).all():
                raise ValueError("Nonfinite data after preprocessing")
            yield View(torch.as_tensor(x, device=device, dtype=torch.float32),
                       torch.as_tensor(labels, device=device, dtype=torch.float32),
                       float(scaler.mean_[0]), float(scaler.scale_[0]))


# ---- Native decoder. Mean after sorting is exactly the functional used by predict_stats.
LOCAL_BATCH = 512


def _stats(raw: Tensor) -> Tensor:
    if raw.size(-1) != 999:
        raise ValueError("Expected the v2 regression head")
    return enforce_monotonicity(raw.float(), method="sort").mean(-1)


class Frozen:
    """Immutable TabICLv2 backbone and one execution policy for all methods."""

    def __init__(self, checkpoint: Path = CHECKPOINT, precision: str = "fp32", device: str = "cuda"):
        if precision not in ("first", "fp32"):
            raise ValueError(precision)
        if file_hash(checkpoint) != CHECKSUM:
            raise ValueError("Unexpected regression weights")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = TabICL(**state["config"])
        model.load_state_dict(state["state_dict"], strict=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.spec = NeuralSpec.read(self.model)
        self.cfg = InferenceConfig()
        self.precision = precision
        for mgr in (self.cfg.COL_CONFIG, self.cfg.ROW_CONFIG, self.cfg.ICL_CONFIG):
            mgr.device = torch.device(device)
            mgr.use_amp = precision != "fp32"
            mgr.use_fa3 = False
        if model.max_classes or model.num_quantiles != 999 or len(self.spec.icl) != 12:
            raise ValueError("Expected the frozen regression checkpoint")

    @torch.no_grad()
    def encode(self, view: View, extra: Tensor | None = None) -> Context:
        """Compute representations and ICL label embeddings exactly once."""
        x, y = view.x, view.y
        k = len(y)
        with ShapeTrace(self.model).capture() as trace:
            h = tiled_rows(self.model, x[None], y[None], self.cfg, self.precision, extra_groups=extra)
            with torch.autocast(x.device.type, enabled=self.cfg.ICL_CONFIG.use_amp):
                active = self.model.icl_predictor.prepare_repr_cache(h[:, :k].clone(), y[None])
        added = extra.size(2) if extra is not None else 0
        bill = self.spec.count(k, len(x) - k, x.size(1), added=added)
        return Context(self, view, h, active, trace.actual, bill)


def _local_bill(spec: NeuralSpec, full: dict[str, int], k: int, q: int) -> dict[str, int]:
    """Charge full prefix and independent (k+1, k) work for each query."""
    out = Counter({name: value for name, value in full.items() if name.startswith(("col_", "row_"))})
    out["icl_label"] = full["icl_label"]
    out["decoder"] = (k + 1) * q * spec.decoder
    for layer in spec.icl:
        for op, cost in layer.costs(q, k + 1, k, math.ceil(q / LOCAL_BATCH)).items():
            out[f"icl_{op}"] += cost
    return dict(out)


def stages(bill: dict[str, int]) -> dict[str, int]:
    """Reduce the verified bill without discarding any matrix product."""
    out = {p: sum(v for key, v in bill.items() if key.startswith(p + "_")) for p in ("col", "row", "icl")}
    out.update(decoder=bill["decoder"])
    if sum(out.values()) != sum(bill.values()):
        raise ValueError("Incomplete FLOPs accounting")
    return out


@dataclass
class Context:
    """One measured encoder prefix shared only as an experimental optimization."""

    engine: Frozen
    view: View
    hidden: Tensor
    active: Tensor
    prefix: Counter
    bill: dict[str, int]

    @property
    def k(self) -> int:
        """Count visible training labels."""
        return len(self.view.y)

    @torch.no_grad()
    def predict(self, delta: Tensor | None = None) -> np.ndarray:
        """Apply an optional row displacement before all 12 interactions."""
        return self.statistics(delta)[0]

    @torch.no_grad()
    def statistics(self, delta: Tensor | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return mean and predictive standard deviation from the same frozen pass."""
        predictor = self.engine.model.icl_predictor
        h = torch.cat((self.active, self.hidden[:, self.k:]), dim=1)
        if delta is not None:
            if delta.shape != h.shape:
                raise ValueError("Invalid row update")
            h = (h.float() + delta).to(h.dtype)
        with ShapeTrace(self.engine.model).capture() as trace:
            with torch.autocast(h.device.type, enabled=self.engine.cfg.ICL_CONFIG.use_amp):
                raw = predictor._icl_predictions_repr_cache(h, self.k)
        trace.actual.update(self.prefix)
        trace.verify(self.bill)
        quantiles = raw[0, self.k:].float()
        spread = quantiles.std(dim=-1).double().cpu().numpy() * self.view.scale
        return self.view.restore(_stats(quantiles)), spread

    @torch.no_grad()
    def localized(self) -> tuple[np.ndarray, dict[str, int]]:
        """Run the frozen per-query kNN baseline using the full support scaler."""
        k = min(32, self.k)
        keys, query = self.hidden[0, :self.k], self.hidden[0, self.k:]
        ids = cosine_neighbors(keys, query, k)
        predictor = self.engine.model.icl_predictor
        predictions = []
        with ShapeTrace(self.engine.model).capture() as trace:
            with torch.autocast(query.device.type, enabled=self.engine.cfg.ICL_CONFIG.use_amp):
                for index, z in zip(ids.split(LOCAL_BATCH), query.split(LOCAL_BATCH), strict=True):
                    h = torch.cat((self.active[0][index], z[:, None]), dim=1)
                    raw = predictor._icl_predictions_repr_cache(h, k)
                    predictions.append(_stats(raw[:, k]))
        bill = _local_bill(self.engine.spec, self.bill, k, len(query))
        trace.actual.update(self.prefix)
        trace.verify(bill)
        cost = stages(bill)
        cost["search"] = 2 * len(query) * self.k * query.size(-1)
        return self.view.restore(torch.cat(predictions)), cost
