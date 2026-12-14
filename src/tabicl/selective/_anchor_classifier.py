"""One real K-row context, an all-support shallow index and a support-only readout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import Tensor

from tabicl import TabICLClassifier
from tabicl._model._anchor_cache import AnchorKV
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_distinct import LEAF_BUDGETS, DistinctIndex, LeafMemory
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_groups import GroupScale, RankGroups
from tabicl._model._anchor_index import EvidenceIndex, WindowIndex
from tabicl._model._anchor_metric import MAPS
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_policy import RULES, AnchorPlan
from tabicl._model._anchor_posterior import OmittedPrior, ResolutionMessage, RowMessage
from tabicl._model._tiled_context import PRECISIONS, tiled_logits
from tabicl._sklearn.sklearn_utils import validate_data

from . import _device_table


READOUTS = {
    "hold": (),
    "direct": (),
    "posterior": ("posterior",),
    "temp": ("empty",),
    "local": ("pool", "delta"),
    "axis": ("pool", "delta", "axis"),
    "conditional": ("pool", "delta", "pair"),
    "unique": ("pool", "delta", "pair", "exact", "tree", "gap"),
    "expand": ("pool", "delta", "pair", "exact", "tree", "gap"),
}


class AnchorClassifier(ClassifierMixin, BaseEstimator):
    """Fit a single-view TabICLv2 with selective deep supports.

    Parameters
    ----------
    model_path : str or pathlib.Path
        Local official classifier checkpoint. No auto-download.
    active_rows : int, default=8192
        Maximum number of training rows to use as deep keys. At or above N
        the estimator uses all rows without reserving a calibration fold.
    selection : str, default="impact"
        Anchor selection policy. "sample" uses stratified sampling. "impact"
        uses estimated deletion effects within fixed class quotas. "guided"
        selects between these policies using support-only local log gains.
    readout : str, default="conditional"
        "hold" skips probe updates and keeps the calibration fold separate.
        "direct" returns the original decoder outputs and makes all N-K
        non-active rows available to the input memory. "posterior" uses
        two coefficients to calibrate deep logits and the omitted-class
        estimate on P, and requires row_memory. "temp" adjusts
        the temperature, "local" adds multiscale full and missing neighbor
        evidence. "axis" and "conditional" also retrieve labels in sorted rank
        windows with one or two support-selected coordinates.
        "unique" searches distinct keys with full class distributions and
        direct exact-match votes. "expand" counts a key with its original
        multiplicity, averaging labels when a rank cuts through a tie.
    probe_rows : int, default=4096
        Reserve up to this many rows before selecting anchors. Probe rows are
        extra queries. They are excluded from the calibration index, but are
        part of the full support memory for predictions.
    metric_steps : int, default=16
        Number of training-split updates to the diagonal neighbor metric.
    penalty : float, default=24
        Ridge penalty toward unchanged model logits in the calibration fit.
    device : str, optional
        PyTorch device for the backbone and memory.
    use_amp : bool, default=False
        Enable AMP in the row encoder and ICL. Uses first-block protection
        in the column encoder by default.
    encoder : str, optional
        Explicit tiled column precision, e.g. "first" or "fp32".
    random_state : int, default=42
        Preprocessing seed for the single frozen view.
    sample_seed : int, default=0
        Seed for the independent probe split and support-only operations.
    cache : bool or "index", default=False
        Run K support and P calibration rows once in fit. Retain only the K
        deep keys and values, inducing summaries and readout coefficients.
        Set "index" to also prepare ordered label counts and metric weights
        for repeated lookups without sorting or renormalizing the bank.
    feature_groups : str, default="none"
        "axis" appends multiscale rank votes from rows outside K and P to
        the pretrained column groups. "joint" also resolves ties using a
        second ordering. "repeats" uses the axis plus exact class counts
        and log frequency if at least 1% of omitted rows have a duplicate
        there. No extra neural support tokens are added.
    min_class_rows : int, default=0
        Exchange selected rows to protect classes in the visible support.
        Cap each minimum by the available class size and floor(K / classes).
        Does not increase the number of keys or use calibration labels.
    representation : str, default="linear"
        Coordinates for the shallow neighbor index only. "hybrid" combines
        raw and empirical rank coordinates in a single search. "ranks" and
        "normal" use ranks or normal scores alone. "indicator" and "mixed"
        use additional membership coordinates for low-cardinality features.
    preprocessing : {"official", "device", "codes"}, default="official"
        Keep the upstream pipeline, or compute column filtering, normalization
        and clipping on the target device. "codes" also vectorizes category
        lookups on supported pandas tables. The two accelerated variants are
        restricted to a single unshuffled view without power transforms.
    leaf_memory : {"none", "low", "deep", "wide", "long"}, default="none"
        Fit additional class logits on the non-probe support bank using
        16, 48, 32 or 96 trees respectively. Requires "unique" or "expand".
        Probes do not enter the fit. All downstream tree work is per table.
    leaf_replay : bool, default=False
        Re-estimate leaf updates on only the K active examples using
        the same tree structure. Include the difference in the readout.
    leaf_graph : bool, default=False
        Record one local CUDA graph per tree fit to reduce launch overhead.
        The estimator retains only fitted leaf parameters.
    inverted_min_keys : int, default=0
        For "unique" and "expand", use an approximate local search when
        the number of distinct keys reaches this limit. Set to zero for
        exact search. Only the shallow neighbor channel is approximated.
    row_memory : {"none", "local", "low", "wide", "deep"}, default="none"
        Learn a class posterior solely from omitted examples, calibrating
        it on an internal split. "local" uses proximity, ordered and equal
        keys. Other enabled values add the named leaf budget. At least 256
        omitted examples are required when K < N. The active representations
        are used to learn a regularized map to these scores and back.
    row_gain : float, default=0.5
        Scale the posterior innovation applied to both active rows and
        queries before ICL. A zero gain retains the shallow estimate as
        an output-only control with a posterior readout or a score blend.
    cross_read : {False, True, "loo", "fold", "paired"}, default=False
        After fitting the shallow posterior on omitted records, restore
        its internal holdout and one half of K to each address book. Active
        rows look up the opposite half. Other rows average the two reads.
        Both active halves share a single deep context. With "loo" compile
        just one full address book, subtracting each row from its own votes.
        With "fold", fit the tree and metric on all omitted rows and use
        one address book. Calibrate active scores by hiding one half of K
        labels at a time. Fit a final readout on all K for the queries.
        With "paired", also fit each active projection on its own held-out
        half of scores, keeping a single joint projection for test queries.
        Both use direct readout and a boolean prior_shift because the
        shallow predictor already includes the full class prior.
    prior_shift : {False, True, "both"}, default=False
        Adjust direct logits by the log class-frequency ratio of full
        versus selected supports. With "both" also adjust the shallow logits
        by full versus omitted prior before blending. Preserve native labels.
    blend : float, default=0
        Fixed weight of the same shallow logits in a direct readout. Use
        zero to isolate the contribution of the input-side write.
    fused_histogram : bool, default=False
        Opt in to a support-only Triton backend for the residual trees
        in row_memory. Requires NVIDIA CUDA and Triton. The first call
        can include compilation time for each bin and class count.
    row_weighting : {"fixed", "resolution", "variance"}, default="fixed"
        Multiply each hidden update by the support-only probability
        dispersion factor. "variance" uses the ratio to the corresponding
        categorical variance, "resolution" uses its square root. Both
        require paired cross-reading. Neither measures prediction accuracy.
    exact_pairs : bool, default=False
        Add up to 21 class contrasts for exact matches on one or two
        columns from the omitted support set. Requires paired cross-reading.
    class_moments : bool, default=False
        Fit regularized class-conditional means and covariances on the
        omitted rows. Adds four class contrasts and uses quadratic storage
        in the number of features. Requires paired cross-reading.

    Notes
    -----
    This experimental path supports 2 to 10 native classes. All training rows
    undergo the usual preprocessing. Only K + P + Q rows reach the neural
    encoder. There are no per-query contexts or synthetic summary tokens.
    Without caching, each prediction call includes the probe readout fit.
    The index is retained on device and neighbor distances are tiled.
    """

    def __init__(
        self,
        model_path: str | Path,
        active_rows: int = 8192,
        selection: str = "impact",
        readout: str = "conditional",
        probe_rows: int = 4096,
        metric_steps: int = 16,
        penalty: float = 24.,
        device: str | None = None,
        use_amp: bool = False,
        encoder: str | None = None,
        random_state: int = 42,
        sample_seed: int = 0,
        cache: bool | str = False,
        feature_groups: str = "none",
        min_class_rows: int = 0,
        representation: str = "linear",
        preprocessing: str = "official",
        leaf_memory: str = "none",
        leaf_replay: bool = False,
        leaf_graph: bool = False,
        inverted_min_keys: int = 0,
        row_memory: str = "none",
        row_gain: float = .5,
        cross_read: bool | str = False,
        prior_shift: bool | str = False,
        blend: float = 0.,
        fused_histogram: bool = False,
        row_weighting: str = "fixed",
        exact_pairs: bool = False,
        class_moments: bool = False,
    ):
        self.model_path = model_path
        self.active_rows = active_rows
        self.selection = selection
        self.readout = readout
        self.probe_rows = probe_rows
        self.metric_steps = metric_steps
        self.penalty = penalty
        self.device = device
        self.use_amp = use_amp
        self.encoder = encoder
        self.random_state = random_state
        self.sample_seed = sample_seed
        self.cache = cache
        self.feature_groups = feature_groups
        self.min_class_rows = min_class_rows
        self.representation = representation
        self.preprocessing = preprocessing
        self.leaf_memory = leaf_memory
        self.leaf_replay = leaf_replay
        self.leaf_graph = leaf_graph
        self.inverted_min_keys = inverted_min_keys
        self.row_memory = row_memory
        self.row_gain = row_gain
        self.cross_read = cross_read
        self.prior_shift = prior_shift
        self.blend = blend
        self.fused_histogram = fused_histogram
        self.row_weighting = row_weighting
        self.exact_pairs = exact_pairs
        self.class_moments = class_moments

    @classmethod
    def from_budget(
        cls,
        model_path: str | Path,
        active_rows: int,
        *,
        sample_seed: int = 17,
        cache: bool | str = False,
        device: str | None = None,
        use_amp: bool = True,
        variant: str = "original",
    ) -> AnchorClassifier:
        """Construct the single-context, cross-fitted row-memory recipe.

        Parameters
        ----------
        model_path : str or pathlib.Path
            Local TabICLv2 classifier checkpoint.
        active_rows : int
            Number of deep supports K. Use (len(y) + 3) // 4 for a quarter
            of a long training table. For compression use K >= 2 and leave
            at least 256 omitted examples. K >= N requests a full context.
        sample_seed : int, default=17
            Random seed for support selection and the shallow fit.
        cache : bool or "index", default=False
            Use "index" for repeated queries. Cached AMP predictions may
            differ slightly from a joint support and query forward.
        device : str, optional
            PyTorch device, e.g. "cuda:0".
        use_amp : bool, default=True
            Protect the first column block, or set False for full FP32.
        variant : str, default="original"
            "original" uses extra column groups and a fixed hidden update.
            All other choices use only the original neural input columns.
            "resolution" shrinks the update using support probability
            dispersion. "fixed" keeps its original gain. "output_only"
            disables the hidden update. Each choice keeps the same ordered
            support IDs, class correction and 25% shallow output weight.
            "variance" uses the squared resolution factor without extra
            keys. "pair_variance", "pair_resolution" and "pair_output_only"
            add the same U-only exact dictionary to the respective modes.
            "union_variance", "union_resolution" and "union_output_only"
            also read four additional contrasts from omitted-row moments.
            No variant chooses the settings using test labels.

        Returns
        -------
        AnchorClassifier
            An unfitted, cloneable estimator. Neural weights remain frozen.
            Two calibration folds share one sequence of K deep supports.
        """
        variants = (
            "original", "resolution", "fixed", "output_only", "variance",
            "pair_variance", "pair_resolution", "pair_output_only",
            "union_variance", "union_resolution", "union_output_only",
        )
        if variant not in variants:
            raise ValueError("Unknown single-context variant")
        mode = variant.removeprefix("pair_").removeprefix("union_")
        return cls(
            model_path=model_path, active_rows=active_rows, selection="sample", readout="direct",
            probe_rows=4096, sample_seed=sample_seed, min_class_rows=2048, cache=cache,
            device=device, use_amp=use_amp, encoder="first" if use_amp else "fp32",
            feature_groups="repeats" if variant == "original" else "none",
            representation="hybrid", preprocessing="codes", row_memory="wide",
            row_gain=0. if mode == "output_only" else .5,
            row_weighting=mode if mode in ("resolution", "variance") else "fixed",
            exact_pairs=variant.startswith(("pair_", "union_")), class_moments=variant.startswith("union_"),
            cross_read="paired", prior_shift=True, blend=.25,
        )

    def _tensor(self, array: np.ndarray | Tensor) -> Tensor:
        return torch.as_tensor(array, device=self.engine_.device_, dtype=torch.float32)

    @torch.no_grad()
    def fit(self, X, y) -> AnchorClassifier:
        """Fit preprocessing, draw a probe fold, then select and index support rows."""
        engine, precision = self._engine(X, y, 1)
        views = engine.ensemble_generator_.transform(X=None, mode="train")
        (xs, ys), = views.values()
        return self._fit_view(engine, precision, xs[0], ys[0])

    def _engine(self, X, y, views: int) -> tuple[TabICLClassifier, str]:
        if (not isinstance(self.active_rows, int) or self.active_rows < 1 or self.selection not in RULES
                or not isinstance(self.min_class_rows, int) or self.min_class_rows < 0 or self.representation not in MAPS
                or self.feature_groups not in ("none", "axis", "joint", "repeats")
                or self.preprocessing not in ("official", "device", "codes")
                or self.row_weighting not in ("fixed", "resolution", "variance")
                or not isinstance(self.exact_pairs, bool) or not isinstance(self.class_moments, bool)
                or ((self.row_weighting != "fixed" or self.exact_pairs or self.class_moments)
                    and self.cross_read != "paired")
                or not isinstance(self.fused_histogram, bool)
                or (self.fused_histogram and self.row_memory not in ("low", "wide", "deep"))
                or self.row_memory not in ("none", "local", "low", "wide", "deep")
                or (not isinstance(self.cross_read, bool) and self.cross_read not in ("loo", "fold", "paired"))
                or (self.cross_read in ("fold", "paired") and (self.readout != "direct" or self.prior_shift == "both"))
                or (not isinstance(self.prior_shift, bool) and self.prior_shift != "both")
                or (self.prior_shift == "both" and not self.blend)
                or not isinstance(self.blend, (float, int)) or not 0 <= self.blend <= 1
                or ((self.prior_shift or self.blend) and self.readout != "direct")
                or ((self.readout == "posterior" or self.cross_read or self.blend) and self.row_memory == "none")
                or (self.cross_read and self.active_rows < 2)
                or not isinstance(self.row_gain, (float, int)) or not np.isfinite(self.row_gain)
                or (views != 1 and self.preprocessing != "official")
                or self.leaf_memory not in ("none", *LEAF_BUDGETS)
                or type(self.inverted_min_keys) is not int or self.inverted_min_keys < 0
                or (self.inverted_min_keys and self.readout not in ("unique", "expand"))
                or (self.leaf_memory != "none" and self.readout not in ("unique", "expand"))
                or not isinstance(self.leaf_replay, bool) or not isinstance(self.leaf_graph, bool)
                or (self.leaf_memory == "none" and (self.leaf_replay or self.leaf_graph))
                or self.cache not in (True, False, "index")
                or self.readout not in READOUTS or not isinstance(self.probe_rows, int) or self.probe_rows < 1
                or not isinstance(self.metric_steps, int) or self.metric_steps < 0
                or self.penalty <= 0 or not np.isfinite(self.penalty)):
            raise ValueError("Invalid selective prediction settings")
        precision = self.encoder if self.encoder is not None else ("first" if self.use_amp else "fp32")
        if precision not in PRECISIONS or (not self.use_amp and precision not in ("fp32", "inherit")):
            raise ValueError("Expected a supported precision policy compatible with use_amp")
        engine = TabICLClassifier(
            model_path=self.model_path, allow_auto_download=False, n_estimators=views,
            device=self.device, use_amp=self.use_amp, use_fa3=False, random_state=self.random_state,
            support_many_classes=False,
        )
        if self.preprocessing == "official":
            engine.fit(X, y)
        else:
            _device_table.fit_device(engine, X, y, self.preprocessing == "codes")
        if not 2 <= engine.n_classes_ <= min(10, engine.model_.max_classes):
            raise ValueError("A native classifier with 2 to 10 classes is required")
        return engine, precision

    def _fit_view(
        self,
        engine: TabICLClassifier,
        precision: str,
        x: np.ndarray | Tensor,
        labels: np.ndarray | Tensor,
        plan: AnchorPlan | None = None,
    ) -> AnchorClassifier:
        self.engine_, self.precision_ = engine, precision
        self.classes_, self.n_features_in_ = engine.classes_, engine.n_features_in_
        if hasattr(engine, "feature_names_in_"):
            self.feature_names_in_ = engine.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.support_, self.labels_ = self._tensor(x), self._tensor(labels)
        n = len(self.labels_)
        self.n_contexts_ = 1
        self.support_slots_ = self.unique_support_ = min(n, self.active_rows)
        self.memory_, self.order_ = None, None
        self.kv_, self.calibration_ = None, None
        self.groups_, self.scale_ = None, None
        self.lookup_, self.input_tables_ = None, None
        self.probe_lookup_, self.leaves_ = None, None
        self.repeats_, self.shift_, self.shallow_shift_ = None, None, None
        self.posterior_, self.projection_, self.query_gain_ = None, None, None
        self.selected_by_ = "full"
        if n <= self.active_rows:
            self.ids_ = torch.arange(n, device=self.labels_.device)
            self.probes_ = self.ids_[:0]
            self.reserved_ = self.probes_
        else:
            plan = plan or AnchorPlan.build(
                self.support_, self.labels_, engine.n_classes_, self.support_slots_, self.sample_seed,
                self.probe_rows, self.selection, self.min_class_rows,
            )
            self.ids_, self.probes_, self.selected_by_ = plan.ids, plan.probes, plan.effective
            self.reserved_ = plan.probes
            if self.readout == "direct":
                self.probes_ = self.probes_[:0].clone()
            if self.prior_shift:
                total = self._prevalence(self.labels_)
                delta = total - self._prevalence(self.labels_[self.ids_])
                self.shift_ = delta - delta.mean()
            available = n - len(plan.ids) - len(self.probes_)
            if self.row_memory != "none" and available < 256:
                raise ValueError("Row memory needs at least 256 omitted support rows")
            if self.feature_groups != "none" and available:
                self.groups_ = RankGroups.fit(
                    self.support_, self.labels_, engine.n_classes_, plan.ids, self.probes_, self.sample_seed,
                    pairs=self.feature_groups == "joint",
                )
                if self.feature_groups == "repeats":
                    bank = EqualRows.build(self.groups_.x, self.groups_.y, engine.n_classes_, self.sample_seed)
                    if bank.repeated >= .01:
                        self.repeats_ = bank
            if self.row_memory != "none":
                if self.groups_ is not None:
                    bank_x, bank_y = self.groups_.x, self.groups_.y
                else:
                    keep = torch.ones(n, dtype=torch.bool, device=self.ids_.device)
                    keep[self.ids_] = False
                    keep[self.probes_] = False
                    bank_x, bank_y = self.support_[keep], self.labels_[keep]
                if self.prior_shift == "both":
                    correction = self._prevalence(self.labels_) - self._prevalence(bank_y)
                    self.shallow_shift_ = correction - correction.mean()
                budget = "none" if self.row_memory == "local" else self.row_memory
                anchors = (self.support_[self.ids_], self.labels_[self.ids_]) if self.cross_read else None
                if self.cross_read in ("fold", "paired"):
                    self.posterior_ = FoldPrior.fit(
                        bank_x, bank_y, engine.n_classes_, self.sample_seed, budget, self.metric_steps, anchors,
                        fused_histogram=self.fused_histogram, exact_pairs=self.exact_pairs,
                        class_moments=self.class_moments,
                    )
                else:
                    self.posterior_ = OmittedPrior.fit(
                        bank_x, bank_y, engine.n_classes_, self.sample_seed, budget, steps=self.metric_steps,
                        anchors=anchors, leave_one_out=self.cross_read == "loo", fused_histogram=self.fused_histogram,
                    )
            if self.readout == "hold":
                # Reserve the same rows for the matched control but never execute them.
                self.probes_ = self.probes_[:0].clone()
            elif self.readout not in ("temp", "direct", "posterior"):
                self._build_index(plan.order)
        if self.cache:
            self._prefill()
        return self

    def _prevalence(self, labels: Tensor) -> Tensor:
        return (torch.bincount(labels.long(), minlength=self.engine_.n_classes_) + 1.).log()

    def _prefill(self) -> None:
        engine = self.engine_
        if self.cache == "index" and self.groups_ is not None:
            source = self.groups_
            cols = (source.order.first,)
            primary = WindowIndex.build(source.x, source.y, source.classes, cols)
            secondary = None
            if self.feature_groups == "joint":
                secondary = WindowIndex.build(source.x, source.y, source.classes, (*cols, source.order.second))
            self.input_tables_, self.groups_ = (primary, secondary), None
        x = self.support_[torch.cat((self.ids_, self.probes_))]
        message = self._message(x, len(self.ids_))
        self.kv_, raw = AnchorKV.prefill(
            engine.model_, x, self.labels_[self.ids_], engine.inference_config_, engine.n_classes_, self.precision_,
            extra_groups=self._extra(x, fit=True), row_message=message if self.row_gain else None,
        )
        if message is not None:
            self.projection_ = message.projection
            if isinstance(message, ResolutionMessage):
                self.query_gain_ = message.query_gain
        if len(self.probes_):
            prior = message.scores[len(self.ids_):] if message is not None else None
            self.calibration_ = self._calibrate(raw / engine.softmax_temperature, prior)
            self.probe_lookup_ = None
        if self.cache == "index" and self.memory_ is not None:
            self.lookup_ = EvidenceIndex.build(self.memory_, self.order_)
            self.memory_ = None

    def _extra(self, target: Tensor, fit: bool = False) -> Tensor | None:
        if self.groups_ is None and self.input_tables_ is None:
            return None
        col = self.engine_.model_.col_embedder
        width = col.feature_group_size if col.feature_group else 1
        if self.input_tables_ is not None:
            primary, secondary = self.input_tables_
            data = primary.group(target, width, secondary)
        else:
            mode = "axis" if self.feature_groups == "repeats" else self.feature_groups
            data = self.groups_.features(target, width, mode)
        if self.repeats_ is not None:
            evidence = equality_group(self.repeats_.counts(target))
            channels = [round(2 * i / (width - 1)) for i in range(width)] if width > 1 else [-1]
            values = torch.stack([evidence[:, -data.size(1):, j] for j in channels], dim=-1)
            data = torch.cat((data, values), dim=1)
        if self.scale_ is None and not fit:
            return GroupScale.fit(data, len(self.ids_)).transform(data)
        if fit:
            self.scale_ = GroupScale.fit(data, len(self.ids_))
        return self.scale_.transform(data)

    def _build_index(self, order: ConditionalOrder | None = None) -> None:
        cls = self.engine_.n_classes_
        distinct = self.readout in ("unique", "expand")
        conditional = self.readout == "conditional" or distinct
        use_order = self.readout == "axis" or conditional
        memory = RetrievalCalibration.fit(
            self.support_, self.labels_, cls, self.ids_, self.probes_, self.sample_seed,
            self.metric_steps, order is None and use_order,
            self.representation,
        )
        if order is not None and use_order:
            memory.column = order.first
        if conditional and memory.column is not None:
            self.order_ = order or ConditionalOrder.fit(
                self.support_[memory.visible], self.labels_[memory.visible], cls, self.sample_seed, memory.column,
            )
            # There is no single-axis feature in the conditional model.
            memory.column = None
        if distinct:
            if self.leaf_memory != "none":
                self.leaves_ = LeafMemory.fit(
                    memory, self.sample_seed, self.leaf_memory, self.leaf_replay, self.leaf_graph,
                )
            config = memory, self.order_, self.readout, self.sample_seed
            self.probe_lookup_ = DistinctIndex.build(*config, True, self.inverted_min_keys)
            self.lookup_ = DistinctIndex.build(*config, False, self.inverted_min_keys)
            return
        self.memory_ = memory

    @property
    def cache_bytes_(self) -> int:
        """Retained tensor storage, excluding model weights and CPU preprocessing."""
        check_is_fitted(self, "ids_")
        tensors = [self.support_, self.labels_, self.ids_, self.probes_, self.reserved_]
        view = self.engine_.ensemble_generator_
        if isinstance(view, _device_table.DeviceView):
            tensors.extend(view.scale.tensors())
            tensors.extend((view.supports, view.labels))
        if self.memory_ is not None:
            tensors += [self.memory_.visible, *[v for v in vars(self.memory_.memory).values() if isinstance(v, Tensor)]]
            if self.memory_.mapping is not None:
                tensors.extend(self.memory_.mapping.tensors())
        if self.calibration_ is not None:
            tensors.append(self.calibration_.weights)
        if self.posterior_ is not None:
            tensors.extend(self.posterior_.tensors())
        if self.shift_ is not None:
            tensors.append(self.shift_)
        if self.shallow_shift_ is not None:
            tensors.append(self.shallow_shift_)
        if self.projection_ is not None:
            tensors.extend(vars(self.projection_).values())
        if self.query_gain_ is not None:
            tensors.append(self.query_gain_)
        if self.groups_ is not None:
            tensors.extend((self.groups_.x, self.groups_.y))
        if self.repeats_ is not None:
            tensors.extend(self.repeats_.tensors())
        if self.scale_ is not None:
            tensors.extend((self.scale_.mean, self.scale_.scale))
        if self.lookup_ is not None:
            tensors.extend(self.lookup_.tensors())
        if self.probe_lookup_ is not None:
            tensors.extend(self.probe_lookup_.tensors())
        if self.leaves_ is not None:
            tensors.extend(self.leaves_.tensors())
        if self.input_tables_ is not None:
            for table in self.input_tables_:
                if table is not None:
                    tensors.extend(table.tensors())
        used = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())
        return used + (self.kv_.storage_bytes if self.kv_ is not None else 0)

    def _query(self, X) -> Tensor:
        engine = self.engine_
        X = validate_data(engine, X, reset=False, dtype=None, skip_check_array=True)
        values = engine.X_encoder_.transform(X)
        views = engine.ensemble_generator_.transform(values, mode="test")
        return self._tensor(next(iter(views.values()))[0][0])

    def _message(self, x: Tensor, k: int) -> RowMessage | None:
        if self.posterior_ is None:
            return None
        order = self.posterior_.order if self.cross_read == "paired" and k else None
        scores = self.posterior_.read(x, k)
        projection = None if k else self.projection_
        if self.row_weighting in ("resolution", "variance"):
            return ResolutionMessage(
                scores, k, self.row_gain, projection, order, self.query_gain_, variance=self.row_weighting == "variance",
            )
        return RowMessage(scores, k, self.row_gain, projection, order)

    def _forward(self, query: Tensor) -> tuple[Tensor, Tensor | None]:
        x, y = self.support_, self.labels_
        engine = self.engine_
        k = len(self.ids_) if self.kv_ is None else 0
        rows = torch.cat((x[self.ids_], x[self.probes_], query)) if k else query
        message = self._message(rows, k)
        update = message if self.row_gain else None
        if self.kv_ is not None:
            raw = self.kv_.logits(
                engine.model_, query, engine.inference_config_, extra_groups=self._extra(query), row_message=update,
            )
        else:
            raw = tiled_logits(
                engine.model_, rows[None], y[self.ids_][None], engine.inference_config_,
                engine.n_classes_, self.precision_, extra_groups=self._extra(rows), row_message=update,
            )[0].float()
        prior = message.scores[k:] if message is not None else None
        return raw / engine.softmax_temperature, prior

    def _deep(self, query: Tensor) -> Tensor:
        return self._forward(query)[0]

    def _evidence(
        self, query: Tensor, logits: Tensor, holdout: bool, prior: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.readout == "posterior" and self.posterior_ is not None:
            shallow = prior if prior is not None else self.posterior_.read(query)
            return {"deep": logits - logits.mean(1, keepdim=True), "posterior": shallow}
        if self.lookup_ is not None:
            lookup = self.probe_lookup_ if holdout else self.lookup_
            if lookup is None:
                raise ValueError("The prepared prediction bank includes calibration labels")
            terms = lookup.terms(query, logits)
            if self.leaves_ is not None:
                terms.update(self.leaves_.terms(query))
            return terms
        index = self.memory_
        if index is None:
            return {"deep": logits - logits.mean(1, keepdim=True)}
        terms = index.terms(query, logits, calibration=holdout)
        if self.order_ is not None:
            x, y = self.support_, self.labels_
            if holdout:
                x, y = x[index.visible], y[index.visible]
            terms.update(self.order_.terms(x, y, query, self.engine_.n_classes_))
        return terms

    def _calibrate(self, logits: Tensor, prior: Tensor | None = None) -> Calibration:
        fit = self._evidence(self.support_[self.probes_], logits, True, prior)
        return Calibration.fit(fit, self.labels_[self.probes_], READOUTS[self.readout], self.penalty)

    def _correct(self, query: Tensor, logits: Tensor, prior: Tensor | None = None) -> Tensor:
        if self.calibration_ is not None:
            return self.calibration_.apply(self._evidence(query, logits, False, prior))
        p = len(self.probes_)
        if not p:
            if self.shift_ is not None:
                logits = logits + self.shift_
            if self.blend and self.posterior_ is not None:
                if prior is None or logits.shape != prior.shape:
                    raise ValueError("The blend requires paired deep and shallow query logits")
                if self.shallow_shift_ is not None:
                    prior = prior + self.shallow_shift_
                logits = (1. - self.blend) * logits + self.blend * prior
            return logits
        model = self._calibrate(logits[:p], None if prior is None else prior[:p])
        return model.apply(self._evidence(query, logits[p:], False, None if prior is None else prior[p:]))

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        """Predict independent test rows and return probabilities in training label order."""
        check_is_fitted(self, "ids_")
        query = self._query(X)
        if self.readout == "posterior" or self.blend:
            scores = self._correct(query, *self._forward(query))
        else:
            scores = self._correct(query, self._deep(query))
        order = next(iter(self.engine_.ensemble_generator_.class_shuffles_.values()))[0]
        return scores.softmax(1).cpu().numpy()[:, order]

    def predict(self, X) -> np.ndarray:
        """Return the training label with maximum predicted probability."""
        check_is_fitted(self, "ids_")
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
