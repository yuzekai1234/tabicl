"""View-aware ablations with complete row and probe counts across contexts."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

from tabicl._model._active import cyclic_indices
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._sklearn.sklearn_utils import validate_data

from ._anchor_classifier import AnchorClassifier
from ._classifier import _ordered


class AnchorEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Average predictions of K-row contexts on the original TabICL preprocessing views.

    Parameters
    ----------
    estimator : AnchorClassifier
        Template, cloned once per actual preprocessing view. Each view receives
        its own K-row budget and probe readout. Backbone weights are shared.
    n_estimators : int, default=4
        Request this many preprocessing views, as for TabICLClassifier.
    sampling : {"independent", "shared", "cycle"}, default="independent"
        Use separate partitions of each view into anchors, probes and omitted
        memory, reuse the first partition, or cycle stratified samples within
        a fixed visible set. The latter requires selection="sample" and no class minimum.

    Notes
    -----
    This is a secondary scaling experiment. With V views it executes V*K
    support updates per layer, even if all views use identical support rows.
    The probes_ tensor also counts each execution, including repeated IDs.
    """

    def __init__(self, estimator: AnchorClassifier, n_estimators: int = 4, sampling: str = "independent"):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.sampling = sampling

    @torch.no_grad()
    def fit(self, X, y) -> AnchorEnsembleClassifier:
        """Fit one set of preprocessing transforms, followed by view-specific memories."""
        if (not isinstance(self.estimator, AnchorClassifier) or not isinstance(self.n_estimators, int)
                or self.estimator.preprocessing != "official"
                or self.n_estimators < 1 or self.sampling not in ("independent", "shared", "cycle")
                or (self.sampling == "cycle" and
                    (self.estimator.selection != "sample" or self.estimator.min_class_rows))):
            raise ValueError("Expected a valid view count and compatible sampling policy")
        engine, precision = self.estimator._engine(X, y, self.n_estimators)
        views = _ordered(engine.ensemble_generator_.transform(X=None, mode="train"))
        members = []
        for key, (xs, ys) in views.items():
            for offset, (x, labels) in enumerate(zip(xs, ys)):
                j = len(members)
                member = clone(self.estimator)
                plan = None
                if self.sampling == "independent":
                    member.sample_seed = (member.sample_seed + 104729 * j) % (2**32)
                elif j and len(labels) > member.active_rows:
                    first = members[0][2]
                    ids = first.ids_
                    if self.sampling == "cycle":
                        visible = _complement(reserved[None], len(labels))[0]
                        local = cyclic_indices(first.labels_[visible], member.active_rows, member.sample_seed, j)
                        ids = visible[local]
                    # Refit any axis order on this view. Only row identities are shared.
                    plan = AnchorPlan(ids, reserved, None, first.selected_by_, None)
                member._fit_view(engine, precision, x, labels, plan)
                if not j:
                    reserved = member.reserved_
                members.append((key, offset, member))
        self.engine_, self.members_ = engine, members
        self.classes_, self.n_features_in_ = engine.classes_, engine.n_features_in_
        if hasattr(engine, "feature_names_in_"):
            self.feature_names_in_ = engine.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.n_contexts_ = len(members)
        self.support_slots_ = sum(m.support_slots_ for _, _, m in members)
        self.unique_support_ = torch.cat([m.ids_ for _, _, m in members]).unique().numel()
        self.probes_ = torch.cat([m.probes_ for _, _, m in members])
        return self

    @property
    def cache_bytes_(self) -> int:
        """Return retained per-view tensor storage, deduplicating shared support indices."""
        check_is_fitted(self, "members_")
        total, seen = 0, set()
        for _, _, member in self.members_:
            total += member.cache_bytes_
            local = set()
            for t in (member.ids_, member.probes_, member.reserved_):
                address = t.untyped_storage().data_ptr()
                if address in seen and address not in local:
                    total -= t.untyped_storage().nbytes()
                seen.add(address)
                local.add(address)
        return total + self.probes_.untyped_storage().nbytes()

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """Average temperature-scaled, class-aligned logits across all views."""
        check_is_fitted(self, "members_")
        engine = self.engine_
        X = validate_data(engine, X, reset=False, dtype=None, skip_check_array=True)
        prep = engine.ensemble_generator_
        views = prep.transform(engine.X_encoder_.transform(X), mode="test")
        outputs = []
        for key, offset, model in self.members_:
            query = model._tensor(views[key][0][offset])
            scores = model._correct(query, *model._forward(query))
            outputs.append(scores[:, prep.class_shuffles_[key][offset]])
        return torch.stack(outputs).mean(0).softmax(1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        """Return labels in the original training vocabulary."""
        check_is_fitted(self, "members_")
        return self.classes_[self.predict_proba(X).argmax(1)]
