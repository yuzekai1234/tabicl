"""Device-side version of the canonical unshuffled, no-power preprocessing view.

The reference path is still the scikit-learn implementation. Here the
single-view support filter uses extrema, not sorting, and standardization
and the second outlier pass are computed on the target device. A separate
option accelerates tabular conversion with a fitted pandas index per safe
categorical column. Unsupported inputs use the original numerical encoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.compose import make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from torch import Tensor

from tabicl import TabICLClassifier
from tabicl._sklearn.preprocessing import TransformToNumerical
from tabicl._sklearn.sklearn_utils import validate_data


# ---- Fit category dictionaries on support rows, preserving the reference order
class ColumnCodes:
    """Single-visit categorical encoding for ordinary DataFrames with numeric and string features."""

    def __init__(self, vectorize: bool):
        self.vectorize = vectorize

    @staticmethod
    def _valid(column) -> bool:
        import pandas as pd

        if isinstance(column.dtype, pd.CategoricalDtype):
            dtype = pd.api.types.infer_dtype(column.cat.categories, skipna=True)
            return dtype in ("string", "boolean", "integer", "floating")
        if pd.api.types.is_object_dtype(column.dtype):
            # None may be a separate category under the reference OrdinalEncoder.
            if column.isna().any():
                return False
        return pd.api.types.infer_dtype(column, skipna=True) in ("string", "boolean", "integer")

    @staticmethod
    def _positions(values, column) -> np.ndarray:
        import pandas as pd

        if isinstance(column.dtype, pd.CategoricalDtype):
            # Category order may be different at prediction time. Translate
            # only levels, then gather, keeping the -1 code for missing rows.
            mapping = values.get_indexer(column.cat.categories)
            return np.append(mapping, -1)[column.cat.codes.to_numpy()]
        return values.get_indexer(column)

    def fit_transform(self, x) -> np.ndarray:
        """Fit encodings and optionally return a fast training matrix."""
        self.fallback = None
        self.lookup = {}
        self.numeric = []
        self.imputer = None
        if self.vectorize and hasattr(x, "columns") and x.columns.is_unique:
            import pandas as pd

            categories = make_column_selector(dtype_include=["string", "object", "category", "boolean", "bool"])(x)
            numeric = make_column_selector(dtype_include="number")(x)
            if len(categories) + len(numeric) == x.shape[1] and all(self._valid(x[col]) for col in categories):
                parts = []
                for col in categories:
                    column = x[col]
                    if isinstance(column.dtype, pd.CategoricalDtype):
                        levels = column.cat.categories
                        observed = np.bincount(
                            column.cat.codes.to_numpy(dtype=np.int64) + 1, minlength=len(levels) + 1,
                        )[1:]
                        levels = levels[observed > 0].sort_values()
                        key = self._positions(levels, column)
                    else:
                        key, levels = pd.factorize(column, sort=True, use_na_sentinel=True)
                    self.lookup[col] = pd.Index(levels)
                    parts.append(key[:, None])
                if numeric:
                    self.numeric = numeric
                    self.imputer = SimpleImputer(keep_empty_features=True)
                    parts.append(self.imputer.fit_transform(x[self.numeric]))
                if parts:
                    return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        self.fallback = TransformToNumerical()
        return self.fallback.fit_transform(x)

    def transform(self, x) -> np.ndarray:
        """Reuse the fitted support-only dictionaries. Both unknown and missing values map to -1."""
        if self.fallback is not None:
            return self.fallback.transform(x)
        parts = [self._positions(values, x[col])[:, None] for col, values in self.lookup.items()]
        if self.imputer is not None:
            parts.append(self.imputer.transform(x[self.numeric]))
        return np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]


# ---- Fit the first unshuffled view, with no power transformation
@dataclass
class DeviceScale:
    """Canonical column subset and two-stage clipping statistics on one device."""

    keep: Tensor
    means: Tensor
    scales: Tensor
    low: Tensor
    high: Tensor
    features: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, values: np.ndarray, threshold: float, device: torch.device,
    ) -> tuple[DeviceScale, Tensor]:
        """Return the fitted transform and every filtered, transformed support row."""
        if values.ndim != 2 or min(values.shape) < 1 or not 0 < threshold < float("inf"):
            raise ValueError("Expected a nonempty matrix and a positive clipping threshold")
        x = torch.as_tensor(values, device=device, dtype=torch.float64)
        if not torch.isfinite(x).all():
            raise ValueError("Column encoding must be finite")
        low, high = torch.aminmax(x, dim=0)
        mask = high > low
        if len(x) == 1:
            mask.fill_(True)
        else:
            mask[0] |= ~mask.any()
        keep = torch.nonzero(mask).flatten()
        raw = x.index_select(1, keep)
        sigma, mean = torch.std_mean(raw, dim=0, correction=0)
        scale = sigma + 1e-6
        z = ((raw - mean) / scale).clamp(-100, 100)
        ddof = int(len(x) > 1)
        spread, center = torch.std_mean(z, dim=0, correction=ddof)
        radius = threshold * spread.clamp_min(1e-6)
        valid = (z >= center - radius) & (z <= center + radius)
        total = valid.sum(0)
        location = (z * valid).sum(0) / total.clamp_min(1)
        std = (((z - location).square() * valid).sum(0) / (total - ddof).clamp_min(1)).sqrt()
        margin = threshold * std.clamp_min(1e-6)
        if (total <= ddof).any():
            raise ValueError("Insufficient support values within clipping bounds")
        op = cls(keep, mean, scale, location - margin, location + margin, x.size(1))
        return op, op._clip(z)

    def _clip(self, z: Tensor) -> Tensor:
        z = torch.maximum(self.low - z.abs().log1p(), z)
        return torch.minimum(self.high + z.abs().log1p(), z).float()

    def transform(self, values: np.ndarray) -> Tensor:
        """Process each query independently using only training statistics."""
        if values.ndim != 2 or values.shape[1] != self.features:
            raise ValueError("Incompatible encoded features")
        raw = torch.as_tensor(values, device=self.keep.device, dtype=torch.float64)
        if not torch.isfinite(raw).all():
            raise ValueError("Column encoding must be finite")
        z = (raw.index_select(1, self.keep) - self.means) / self.scales
        return self._clip(z.clamp(-100, 100))

    def tensors(self) -> list[Tensor]:
        """Describe device storage separate from the transformed support bank."""
        return [self.keep, self.means, self.scales, self.low, self.high]


# ---- Single identity view for both dense and selective estimators
class DeviceView:
    """Expose the two phases used by AnchorClassifier without a CPU feature copy."""

    def __init__(self, scale: DeviceScale, supports: Tensor, labels: Tensor, classes: int):
        self.scale = scale
        self.supports = supports
        self.labels = labels
        self.class_shuffles_ = {"none": [np.arange(classes)]}

    def transform(self, X=None, mode: str = "train") -> dict[str, tuple[Tensor, ...]]:
        """Return the transformed support or query rows for the canonical view."""
        if mode == "train" and X is None:
            return {"none": (self.supports[None], self.labels[None])}
        if mode == "test" and X is not None:
            return {"none": (self.scale.transform(X)[None],)}
        raise ValueError("Supply encoded rows only for the test view")


def fit_device(engine: TabICLClassifier, X, y, vectorize: bool) -> None:
    """Initialize a single classifier view with the standard checkpoint and inference settings."""
    if y is None or engine.n_estimators != 1 or engine.kv_cache:
        raise ValueError("Device preprocessing requires labels and a single uncached engine")
    X, y = validate_data(engine, X, y, dtype=None, skip_check_array=True)
    check_classification_targets(y)
    engine._resolve_device()
    engine.n_samples_in_ = len(y)
    engine._build_inference_config()
    engine._load_model()
    engine.model_.to(engine.device_)
    engine.y_encoder_ = LabelEncoder()
    labels = engine.y_encoder_.fit_transform(y)
    engine.classes_ = engine.y_encoder_.classes_
    engine.n_classes_ = len(engine.classes_)
    engine.X_encoder_ = ColumnCodes(vectorize)
    raw = engine.X_encoder_.fit_transform(X)
    if len(raw) != len(labels):
        raise ValueError("Mismatched support and label counts")
    op, rows = DeviceScale.fit(raw, engine.outlier_threshold, engine.device_)
    target = torch.as_tensor(labels, device=engine.device_, dtype=torch.float32)
    engine.ensemble_generator_ = DeviceView(op, rows, target, engine.n_classes_)
    engine.model_kv_cache_ = None
