"""Scikit-learn interface for the experimental full-memory reader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from tabicl import TabICLClassifier
from tabicl._model._compact import CompactCache, compact_indices, compact_logits
from tabicl._model._metric import fit_index
from tabicl._model._reader import ResidualReader
from tabicl._model._regions import Regions
from tabicl._model._selective import RowMemory, predict_rows
from tabicl._model._selective_cache import SelectiveCache, storage_bytes
from tabicl._model.tabicl import TabICL
from tabicl._sklearn.sklearn_utils import validate_data


def _ordered(views: dict) -> dict:
    """Use the benchmark's power-first order regardless of Python hash salt.

    Upstream groups fitted ensemble views using a set of norm method names.
    A permutation is immaterial to ordinary averaging. It can change a
    regional partition or which rows get assigned to which transformation.
    """
    return {k: views[k] for k in sorted(views, key=lambda s: (s != "power", str(s)))}


class _Engine(TabICLClassifier):
    """Load both components in one read, retaining the upstream feature transformations."""

    def _load_model(self) -> None:
        path = Path(self.model_path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "reader" not in state or "selective" not in state:
            raise ValueError("A trained reader checkpoint from scripts/train_selective.py is required")
        self.model_path_, self.model_config_ = path, state["config"]
        self.model_ = TabICL(**self.model_config_)
        self.model_.load_state_dict(state["state_dict"])
        self.model_.eval()
        self.reader_ = ResidualReader(**state["reader"]["config"])
        self.reader_.load_state_dict(state["reader"]["state_dict"])
        self.reader_.to(self.device_).eval()
        self.mode_ = state["selective"]["mode"]
        if self.mode_ not in ("reader_delta", "reader_all", "reader_hybrid", "reader_geometry"):
            raise ValueError("Unknown reader mode")


class SelectiveClassifier(ClassifierMixin, BaseEstimator):
    """Read a full support table with at most K deep support states per view.

    Parameters
    ----------
    model_path : str or pathlib.Path
        A local snapshot with a trained residual reader, or an ordinary
        TabICLv2 classifier checkpoint for memory="features".
    active_rows : int, default=2048
        Upper bound on deep support rows in each view. At or below this
        size the model uses the original dense forward.
    sampling : {"stratified", "cells", "conflict", "coverage", "cycle", "regions"}
        Active set construction using only support data. The cycle strategy
        rotates within each class across ensemble views to improve coverage.
        With memory="features", "regions" dedicates each view to a balanced
        support partition and routes queries using a shared full-table index.
        It needs no trained reader. The K-row contexts are independent of
        the query set. All views are evaluated for each query.
    n_estimators : int, default=2
        Number of original TabICL views. Each view has its own memory.
    cache : bool, default=False
        Build column and selective key/value caches during fit.
    device : str, optional
        Torch device; use "cuda" for the A800 evaluation recipe.
    use_amp : bool, default=False
        Enable mixed precision. FP32 is the reference quality setting.
    random_state : int, default=42
        Seed for the original preprocessing and ensemble views.
    sample_seed : int, default=0
        Seed for active support selection, independent of query order.
    pool : bool, default=False
        Mix in 25 percent local label evidence from the complete feature memory
        in log-probability space. Disabled on the dense fallback.
    memory : {"rows", "features"}, default="rows"
        "rows" uses a trained full row reader. "features" runs the heavy
        encoder only on the active supports and queries. With pool=True it
        retains all supports in a lightweight feature index. With pool=False
        the local label pool is disabled. The region router, if requested,
        still reads all feature rows.
    fp32_columns : bool, default=False
        Keep the target-aware column encoder in full precision when using
        AMP for the row and ICL modules. Also applies to dense fallback.
    pool_metric : {"angular", "l2", "nca"}, default="angular"
        Distance for pool=True. "nca" fits diagonal feature weights on
        labeled support subsets for 16 updates per view. With cache=True
        that fit happens once, otherwise it is repeated by each predict
        call. No TabICL parameters are changed.
    n_regions : int, default=4
        For sampling="regions", a power of two dividing the number of
        available ensemble views. Extra views replicate regions with
        rotating support samples. The first view defines the shared geometry.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int = 2048,
        sampling: str = "stratified",
        n_estimators: int = 2,
        cache: bool = False,
        device: str | None = None,
        use_amp: bool = False,
        random_state: int = 42,
        sample_seed: int = 0,
        pool: bool = False,
        memory: str = "rows",
        fp32_columns: bool = False,
        pool_metric: str = "angular",
        n_regions: int = 4,
    ):
        self.model_path = model_path
        self.active_rows = active_rows
        self.sampling = sampling
        self.n_estimators = n_estimators
        self.cache = cache
        self.device = device
        self.use_amp = use_amp
        self.random_state = random_state
        self.sample_seed = sample_seed
        self.pool = pool
        self.memory = memory
        self.fp32_columns = fp32_columns
        self.pool_metric = pool_metric
        self.n_regions = n_regions

    @torch.no_grad()
    def fit(self, X, y) -> SelectiveClassifier:
        """Fit preprocessing and optional support indexes. TabICL remains frozen."""
        if not isinstance(self.active_rows, int) or self.active_rows < 1 or self.n_estimators < 1:
            raise ValueError("active_rows and n_estimators must be positive integers")
        if self.sampling not in ("stratified", "cells", "conflict", "coverage", "cycle", "regions"):
            raise ValueError("Unknown active-row sampling method")
        if self.memory not in ("features", "rows"):
            raise ValueError("Unknown support memory")
        if self.pool_metric not in ("angular", "l2", "nca") or (not self.pool and self.pool_metric != "angular"):
            raise ValueError("Expected angular, l2 or nca retrieval with pool enabled for non-default metrics")
        if self.memory == "features" and self.sampling not in ("stratified", "cycle", "regions"):
            raise ValueError("Feature memory requires stratified, cycle or regions sampling")
        if self.sampling == "regions" and self.memory != "features":
            raise ValueError("Region routing requires feature memory")
        if not 2 <= len(np.unique(y)) <= 10:
            raise ValueError("Only native classification with 2 to 10 classes is supported")
        self.dense_ = len(y) <= self.active_rows
        if self.sampling == "regions" and not self.dense_:
            if (not isinstance(self.n_regions, int) or not 1 <= self.n_regions <= len(y)
                    or self.n_regions & (self.n_regions - 1) or self.n_estimators % self.n_regions):
                raise ValueError("n_regions must be a power of two dividing n_estimators and fit within the table")
        engine_cls = TabICLClassifier if self.memory == "features" else _Engine
        engine = engine_cls(
            model_path=self.model_path, device=self.device, n_estimators=self.n_estimators,
            kv_cache=self.cache and self.dense_, allow_auto_download=False, support_many_classes=False,
            use_amp=self.use_amp, use_fa3=False, random_state=self.random_state,
            inference_config={"COL_CONFIG": {"use_amp": False}} if self.fp32_columns else None,
        ).fit(X, y)
        if self.memory == "rows" and engine.mode_ == "reader_all" and self.sampling != "stratified":
            raise ValueError("Direct-only reader snapshots use stratified sampling")
        self.engine_ = engine
        self.classes_, self.n_features_in_ = engine.classes_, engine.n_features_in_
        self.n_views_ = sum(map(len, engine.ensemble_generator_.class_shuffles_.values()))
        if self.sampling == "regions" and not self.dense_ and self.n_views_ % self.n_regions:
            raise ValueError("n_regions must divide the number of distinct ensemble views")
        if hasattr(engine, "feature_names_in_"):
            self.feature_names_in_ = engine.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.caches_ = {}
        self.regions_ = None
        if self.cache and not self.dense_:
            offset = 0
            views = _ordered(engine.ensemble_generator_.transform(X=None, mode="train"))
            if self.sampling == "regions":
                self.regions_, selected = self._layout(views)
            for key, (xs, ys) in views.items():
                self.caches_[key] = []
                for i, (x, y_view) in enumerate(zip(xs, ys)):
                    y_tensor = self._tensor(y_view)
                    if self.memory == "features":
                        if self.sampling == "regions":
                            ids = selected[offset + i]
                        else:
                            ids = compact_indices(y_tensor, self.active_rows, self.sample_seed, self.sampling, offset + i)
                        state = CompactCache.prefill(
                            engine.model_, self._tensor(x), y_tensor, engine.inference_config_, engine.n_classes_,
                            ids, self.pool, self.pool_metric, self.sample_seed, offset + i,
                        )
                    else:
                        state = SelectiveCache.prefill(
                            engine.model_, engine.reader_, self._tensor(x), y_tensor, engine.inference_config_,
                            self.active_rows, self.sample_seed, engine.mode_ != "reader_all", self.sampling,
                            view=offset + i, pool=self.pool, metric=self.pool_metric,
                        )
                    self.caches_[key].append(state)
                offset += len(xs)
        return self

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, device=self.engine_.device_, dtype=torch.float32)

    def _layout(self, views: dict) -> tuple[Regions, torch.Tensor]:
        xs, ys = next(iter(views.values()))
        y = self._tensor(ys[0])
        layout = Regions.fit(
            self._tensor(xs[0][:len(y)]), y.long(), self.engine_.n_classes_, self.n_regions, self.n_views_,
            self.sample_seed, learned=False,
        )
        return layout, layout.select(self.active_rows)

    @property
    def cache_bytes_(self) -> int:
        """Count tensor storage in model caches, excluding estimator weights and preprocessing."""
        check_is_fitted(self, "engine_")
        if self.dense_ and self.engine_.model_kv_cache_:
            return sum(
                storage_bytes([*c.col_cache.kv.values(), *c.icl_cache.kv.values()], c.row_repr)
                for c in self.engine_.model_kv_cache_.values()
            )
        total = sum(c.storage_bytes for group in self.caches_.values() for c in group)
        if self.regions_ is not None:
            total += self.regions_.owner.untyped_storage().nbytes()
            total += sum(t.untyped_storage().nbytes() for t in vars(self.regions_.index).values()
                         if isinstance(t, torch.Tensor))
        return total

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """Predict independent query probabilities with upstream class unshuffling and temperature."""
        check_is_fitted(self, "engine_")
        engine = self.engine_
        if self.dense_:
            return engine.predict_proba(X)
        X = validate_data(engine, X, reset=False, dtype=None, skip_check_array=True)
        transformed = engine.X_encoder_.transform(X)
        gen = engine.ensemble_generator_
        views = _ordered(gen.transform(transformed, mode="test" if self.caches_ else "both"))
        weights = None
        if self.sampling == "regions":
            if self.caches_:
                layout = self.regions_
            else:
                layout, selected = self._layout(views)
            # Use the same first preprocessing view for table and query.
            first = next(iter(views.values()))[0][0]
            weights = layout.weights(self._tensor(first[-len(transformed):]))
        outputs = []
        for key, data in views.items():
            for i, (x, order) in enumerate(zip(data[0], gen.class_shuffles_[key])):
                if self.memory == "features":
                    if self.caches_:
                        logits = self.caches_[key][i].logits(engine.model_, self._tensor(x), engine.inference_config_)
                    else:
                        y = self._tensor(data[1][i])
                        if self.sampling == "regions":
                            ids = selected[len(outputs)]
                        else:
                            ids = compact_indices(y, self.active_rows, self.sample_seed, self.sampling, len(outputs))
                        logits = compact_logits(
                            engine.model_, self._tensor(x), y, engine.inference_config_, engine.n_classes_, ids,
                            self.pool, self.pool_metric, self.sample_seed, len(outputs),
                        )
                elif self.caches_:
                    logits = self.caches_[key][i].logits(
                        engine.model_, engine.reader_, self._tensor(x), engine.inference_config_
                    )
                else:
                    memory = RowMemory.encode(
                        engine.model_, self._tensor(x), self._tensor(data[1][i]),
                        engine.inference_config_, engine.n_classes_,
                    )
                    amp = engine.inference_config_.ICL_CONFIG.use_amp
                    method = engine.mode_ if self.sampling == "stratified" else f"reader_{self.sampling}"
                    with torch.autocast(memory.keys.device.type, enabled=amp):
                        logits = predict_rows(
                            engine.model_.icl_predictor, memory, method, self.active_rows,
                            self.sample_seed, reader=engine.reader_, view=len(outputs),
                        )
                    if self.pool:
                        n = len(memory.labels)
                        index = fit_index(
                            memory.raw[:n], memory.labels, memory.n_classes, self.pool_metric,
                            self.sample_seed, len(outputs),
                        )
                        logits = index.lookup(memory.raw[n:]).combine(logits, "pool")
                        del index
                    del memory
                if weights is not None:
                    logits = logits * weights[:, len(outputs):len(outputs) + 1] * self.n_views_
                outputs.append(logits.cpu().numpy()[:, order])
        logits = np.mean(outputs, axis=0)
        p = engine.softmax(logits, axis=-1, temperature=engine.softmax_temperature)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Predict labels in the original class order."""
        check_is_fitted(self, "engine_")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
