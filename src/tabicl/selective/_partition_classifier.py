"""A frozen TabICLv2 view with a globally routed collection of local contexts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from tabicl import TabICLClassifier
from tabicl._model._partition import route_mass
from tabicl._model._partition_plan import GEOMETRIES, SELECTIONS, build_partition
from tabicl._model._partition_batch import packed_prediction
from tabicl._model._selective_cache import storage_bytes
from tabicl._model._tiled_context import PRECISIONS, tiled_logits
from tabicl._sklearn.sklearn_utils import validate_data


class PartitionClassifier(ClassifierMixin, BaseEstimator):
    """Route independently normalized queries to fixed local TabICLv2 contexts.

    Parameters
    ----------
    model_path : str or pathlib.Path
        Local official TabICLv2 classifier checkpoint.
    active_rows : int, default=8192
        Maximum support rows **per context**, not per table. If the entire
        support fits, use the original dense one-view estimator.
    n_regions : int, default=4
        Number of contexts, a power of two. A single preprocessing view
        supplies the features and class encoding to every region.
    allocation : {"plain", "cover", "exchange"}, default="cover"
        "plain" reserves some global rows. "cover" keeps every available
        local row before filling from outside. "exchange" conserves coverage
        while moving some rows to other regions. With "cover" or "exchange"
        the union has min(N, n_regions * active_rows) distinct supports.
    routing : {"soft", "top2", "hard", "mass90", "uniform"}, default="soft"
        "soft" uses all regions. "mass90" keeps the shortest prefix of
        highest weights that covers 90% of the original mass. Only nonzero
        query-context pairs are processed. Training inputs define all regions.
    cache : bool, default=False
        Cache each region's support keys/values during fit, including the
        column encoder. A repeat call never adds prediction rows to memory.
    device : str, optional
        Torch device to use.
    use_amp : bool, default=False
        Use mixed precision. Accuracy should be checked against FP32.
    fp32_columns : bool, default=False
        Keep the target-aware column encoder in full precision in AMP mode.
    random_state : int, default=42
        Seed for the upstream preprocessing pipeline.
    sample_seed : int, default=0
        Seed for the support partition and stratified subsampling.
    normalization : {"none", "power"}, default="none"
        The default matches one unpermuted view of the original estimator.
    context_batch_size : int, default=1
        Maximum number of contexts to process together on a cold prediction.
        Above one, short query suffixes may be padded within each group.
        Cache construction and reuse continue to process one context at a time.
    encoder : str, default="standard"
        Use upstream automatic memory management by default. "inherit"
        uses fixed-size tiles with the configured precision. "amp",
        "fp32", "stem", "summary" and "first" additionally select a
        column precision policy. Tiled execution requires a target-aware,
        non-affine native classifier, no cache, and enough device memory
        to hold the column output. It applies equally to the dense control.
    geometry : str, default="pca"
        "pca" uses repeated median projections. "retain", "evidence",
        "prior" and "separate" optimize support-neighborhood cuts.
        "axis_gain", "axis_local", "axis_hybrid", "axis_euclidean" and
        "axis_adaptive" use a selected feature ordering.
        "gate_strict", "gate_extra" and "gate_margin" use the ordering
        only after checking its added value on disjoint support probes.
        "gate_resolved" and "gate_continuous" check for incremental evidence
        and require sufficiently few ties filling entire rank windows.
        If the check fails, or N < 128, they use "retain".
        Non-default geometries require allocation="cover".
    thinning : {"random", "value", "regional", "matched"}, default="random"
        With fewer deep slots than support rows, "value" attempts to
        preserve the original distribution of labels in shallow
        neighborhoods. It keeps each region's class sample counts fixed.
        "regional" applies this policy only to multivariate partitions.
        "matched" uses rank-local costs in ordered partitions and
        ordinary multivariate costs otherwise.

    Notes
    -----
    The bounds count contexts, including repeated support rows. With four
    regions and 8192 active rows each, the nominal total is 32768 deep
    support slots. A sparse query may visit fewer regions. The full feature
    index is retained regardless of whether key/value caching is enabled.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int = 8192,
        n_regions: int = 4,
        allocation: str = "cover",
        routing: str = "soft",
        cache: bool = False,
        device: str | None = None,
        use_amp: bool = False,
        fp32_columns: bool = False,
        random_state: int = 42,
        sample_seed: int = 0,
        normalization: str = "none",
        context_batch_size: int = 1,
        encoder: str = "standard",
        geometry: str = "pca",
        thinning: str = "random",
    ):
        self.model_path = model_path
        self.active_rows = active_rows
        self.n_regions = n_regions
        self.allocation = allocation
        self.routing = routing
        self.cache = cache
        self.device = device
        self.use_amp = use_amp
        self.fp32_columns = fp32_columns
        self.random_state = random_state
        self.sample_seed = sample_seed
        self.normalization = normalization
        self.context_batch_size = context_batch_size
        self.encoder = encoder
        self.geometry = geometry
        self.thinning = thinning

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=self.engine_.device_, dtype=torch.float32)

    @torch.no_grad()
    def fit(self, X, y) -> PartitionClassifier:
        """Build a single preprocessing view and allocate support contexts before any queries."""
        g = self.n_regions
        if (not isinstance(g, int) or g < 2 or g & (g - 1) or not isinstance(self.active_rows, int)
                or self.active_rows < 1 or (len(y) > self.active_rows and g > len(y))):
            raise ValueError("Expected a positive support budget and a feasible power-of-two region count")
        if self.allocation not in ("plain", "cover", "exchange"):
            raise ValueError("Unknown context allocation")
        if self.geometry not in GEOMETRIES or self.thinning not in SELECTIONS:
            raise ValueError("Invalid partition geometry or thinning rule")
        if self.allocation != "cover" and (self.geometry != "pca" or self.thinning != "random"):
            raise ValueError("Guided partitions require allocation='cover'")
        if not isinstance(self.context_batch_size, int) or self.context_batch_size < 1:
            raise ValueError("context_batch_size must be a positive integer")
        if self.encoder not in ("standard", *PRECISIONS) or (self.encoder != "standard" and self.cache):
            raise ValueError("Expected a supported encoder. Fixed tile encoders require cache=False")
        if self.encoder not in ("standard", "inherit", "fp32") and not self.use_amp:
            raise ValueError("Mixed precision column encoders require use_amp=True")
        if self.routing not in ("soft", "top2", "hard", "mass90", "uniform"):
            raise ValueError("Unknown routing rule")
        if self.normalization not in ("none", "power") or not 2 <= len(np.unique(y)) <= 10:
            raise ValueError("Use a supported normalization and a native 2 to 10 class target")
        self.dense_ = len(y) <= self.active_rows
        engine = TabICLClassifier(
            model_path=self.model_path, device=self.device, n_estimators=1, norm_methods=[self.normalization],
            kv_cache=self.cache and self.dense_, allow_auto_download=False, support_many_classes=False,
            use_amp=self.use_amp, use_fa3=False, random_state=self.random_state,
            inference_config={"COL_CONFIG": {"use_amp": False}} if self.fp32_columns else None,
        ).fit(X, y)
        self.engine_ = engine
        self.classes_, self.n_features_in_ = engine.classes_, engine.n_features_in_
        if hasattr(engine, "feature_names_in_"):
            self.feature_names_in_ = engine.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.partition_ = self.caches_ = self.support_ = self.labels_ = None
        self.n_contexts_ = 1 if self.dense_ else g
        self.support_slots_ = self.unique_support_ = len(y)
        if self.dense_ and self.encoder == "standard":
            return self
        views = engine.ensemble_generator_.transform(X=None, mode="train")
        (xs, ys), = views.values()
        supports, labels = self._tensor(xs[0]), self._tensor(ys[0])
        if self.dense_:
            self.support_, self.labels_ = supports, labels
            return self
        self.partition_ = build_partition(
            supports, labels, engine.n_classes_, g, self.active_rows, self.sample_seed, self.allocation,
            self.geometry, self.thinning,
        )
        self.support_slots_ = int(self.partition_.ids.numel())
        self.unique_support_ = int(self.partition_.ids.unique().numel())
        if self.cache:
            self.caches_ = self.partition_.prefill(
                engine.model_, supports, labels, engine.inference_config_, engine.n_classes_
            )
        else:
            self.support_, self.labels_ = supports, labels
        return self

    def _queries(self, X) -> torch.Tensor:
        engine = self.engine_
        X = validate_data(engine, X, reset=False, dtype=None, skip_check_array=True)
        transformed = engine.X_encoder_.transform(X)
        views = engine.ensemble_generator_.transform(transformed, mode="test")
        return self._tensor(next(iter(views.values()))[0][0])

    @property
    def cache_bytes_(self) -> int:
        """Retained index, support and cache tensor bytes, excluding weights and CPU preprocessing."""
        check_is_fitted(self, "engine_")
        if self.dense_:
            if self.support_ is not None:
                return sum(t.untyped_storage().nbytes() for t in (self.support_, self.labels_))
            caches = self.engine_.model_kv_cache_
            return sum(
                storage_bytes([*c.col_cache.kv.values(), *c.icl_cache.kv.values()], c.row_repr)
                for c in caches.values()
            ) if caches else 0
        total = self.partition_.storage_bytes
        if self.caches_:
            return total + sum(c.storage_bytes for c in self.caches_)
        return total + sum(t.untyped_storage().nbytes() for t in (self.support_, self.labels_))

    @torch.no_grad()
    def context_weights(self, X) -> np.ndarray:
        """Return per-query mixture weights without executing any transformer blocks."""
        check_is_fitted(self, "engine_")
        query = self._queries(X)
        if self.dense_:
            return np.ones((len(query), 1), dtype=np.float32)
        return route_mass(self.partition_.layout.weights(query), self.routing).cpu().numpy()

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """Run only the selected contexts and restore the original class order."""
        check_is_fitted(self, "engine_")
        engine = self.engine_
        if self.dense_ and self.encoder == "standard":
            return engine.predict_proba(X)
        if self.dense_:
            logits = tiled_logits(
                engine.model_, torch.cat((self.support_, self._queries(X)))[None], self.labels_[None],
                engine.inference_config_, engine.n_classes_, self.encoder,
            )[0]
        elif (self.context_batch_size > 1 or self.encoder != "standard") and not self.caches_:
            logits, _, _ = packed_prediction(
                engine.model_, self.partition_, self.support_, self.labels_, self._queries(X),
                engine.inference_config_, engine.n_classes_, self.routing, self.context_batch_size,
                encoder=self.encoder,
            )
        else:
            logits, _ = self.partition_.predict(
                engine.model_, self._queries(X), engine.inference_config_, engine.n_classes_, self.routing,
                self.support_, self.labels_, self.caches_,
            )
        order = next(iter(engine.ensemble_generator_.class_shuffles_.values()))[0]
        logits = logits.cpu().numpy()[:, order]
        probs = engine.softmax(logits, axis=-1, temperature=engine.softmax_temperature)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Choose the most probable label in the training vocabulary."""
        check_is_fitted(self, "engine_")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
