from __future__ import annotations
from typing import Dict, Optional, List, Union, Literal

import torch
from torch import nn, Tensor

from .embedding import ColEmbedding
from .interaction import RowInteraction
from .learning import ICLearning
from .quantile_dist import QuantileToDistribution
from .kv_cache import TabICLCache
from .inference_config import InferenceConfig
from .graph_inject import ColInjector, GraphInjector, order_columns_by_node


class TabICL(nn.Module):
    """A Tabular In-Context Learning Foundation Model.

    TabICL is a transformer-based architecture for in-context learning on tabular data to make
    predictions without fine-tuning. It processes tabular data through three sequential stages:

    1. Column-wise embedding creates distribution-aware embeddings
    2. Row-wise interaction captures interactions between features within each row
    3. Dataset-wise in-context learning to learn patterns from labeled examples and make predictions

    This class is the underlying raw PyTorch module for TabICL. It is not
    intended to be used directly. Instead, use the classes from the top-level
    `tabicl` package such as :class:`tabicl.TabICLClassifier` or
    :class:`tabicl.TabICLRegressor` that wrap this class to include the
    necessary preprocessing of input features and postprocessing of
    predictions.

    Parameters
    ----------
    max_classes : int, default=10
        Determines the task type and output behavior:
        - If max_classes=0: The model performs regression using quantile prediction.
        - If max_classes>0: The model performs classification. This value specifies
          the number of classes the model supports natively. If the number of classes
          in the dataset exceeds this value, mixed-radix ensembling is used during
          column-wise embedding and hierarchical classification is used during in-context learning.

    num_quantiles : int, default=999
        Number of quantiles to predict for regression tasks. Only used when max_classes=0.
        The model directly predicts these quantile values.

    embed_dim : int, default=128
        Model dimension used in the column / row embedding transformers. For the in-context
        learning transformer, the dimension is this value multiplied by the number of CLS tokens.

    col_num_blocks : int, default=3
        Number of induced self-attention blocks in the column embedding transformer.

    col_nhead : int, default=8
        Number of attention heads in the column embedding transformer.

    col_num_inds : int, default=128
        Number of inducing points in the column embedding transformer.

    col_affine : bool, default=False
        If True, computes embeddings as: :math:`\\text{features} \\times W + b`.
        If False, directly uses the set transformer output as embeddings.

    col_feature_group : bool or Literal["same", "valid"], default="same"
        Feature grouping mode:
        - False: No grouping
        - True or "same": Group through circular permutation (output has same number of groups as features)
        - "valid": Group through padding and reshaping (output may have fewer groups)

    col_feature_group_size : int, default=3
        Number of features per group when feature grouping is enabled.

    col_target_aware : bool, default=True
        If True, incorporates target information into column-wise embeddings.

    col_ssmax : bool or str, default="qassmax-mlp-elementwise"
        Type of scalable softmax to use in the column embedding transformer. Note that only the first
        attention layer of the induced self-attention blocks uses SSMax.
        If True, equivalent to "qassmax-mlp-elementwise".
        If False, equivalent to "none".
        If a string, uses the specified scalable softmax type.
        Options include:
            - "none": No scaling applied
            - "ssmax": :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)` where s is learnable per-head parameter
            - "ssmax-mlp": Uses MLP to compute scaling factors based on sequence length
            - "ssmax-mlp-elementwise": Elementwise scaling per head dimension using MLP
            - "qassmax-mlp": Query-aware scaling: :math:`\\text{scale} = \\text{base\\_mlp}(\\log n) \\cdot (1 + \\tanh(\\text{query\\_mlp}(q)))`
            - "qassmax-mlp-elementwise": Elementwise query-aware scaling

    row_num_blocks : int, default=3
        Number of attention blocks in the row interaction transformer.

    row_nhead : int, default=8
        Number of attention heads in the row interaction transformer.

    row_num_cls : int, default=4
        Number of learnable CLS tokens used to aggregate feature information per row.

    row_rope_base : float, default=100000
        Base scaling factor for rotary position encoding in the row interaction transformer.

    row_rope_interleaved : bool, default=True
        If True, uses interleaved rotation where dimension pairs are (0,1), (2,3), etc.
        (the TabICLv1 variant). If False, uses non-interleaved rotation where the
        embedding is split into first half [0:d//2] and second half [d//2:d]
        (the TabICLv2 variant). The two variants are not equivalent; checkpoint
        configs store this flag explicitly.

    icl_num_blocks : int, default=12
        Number of transformer blocks in the in-context learning transformer.

    icl_nhead : int, default=8
        Number of attention heads in the in-context learning transformer.

    icl_ssmax : bool or str, default="qassmax-mlp-elementwise"
        Type of scalable softmax to use in the in-context learning transformer.
        If True, equivalent to "qassmax-mlp-elementwise".
        If False, equivalent to "none".
        If a string, uses the specified scalable softmax type.
        Options include:
            - "none": No scaling applied
            - "ssmax": :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)` where s is learnable per-head parameter
            - "ssmax-mlp": Uses MLP to compute scaling factors based on sequence length
            - "ssmax-mlp-elementwise": Elementwise scaling per head dimension using MLP
            - "qassmax-mlp": Query-aware scaling: :math:`\\text{scale} = \\text{base\\_mlp}(\\log n) \\cdot (1 + \\tanh(\\text{query\\_mlp}(q)))`
            - "qassmax-mlp-elementwise": Elementwise query-aware scaling

    ff_factor : int, default=2
        Expansion factor for feedforward networks across all components.

    dropout : float, default=0.0
        Dropout probability across all components.

    activation : str or unary callable, default="gelu"
        Activation function used throughout the model.

    norm_first : bool, default=True
        If True, uses pre-norm architecture across all components.

    bias_free_ln : bool, default=False
        If True, removes bias from all LayerNorm layers (sets bias=False in nn.LayerNorm).

    zero_init : bool, default=True
        If True, zero-initializes the attention output projections and the second
        feedforward linear layer in every transformer block, so all residual branches
        start as identity (TabICLv1 behavior). Set to False for standard PyTorch
        initialization (used for TabICLv2 pre-training). Only affects freshly
        constructed models; irrelevant when loading a trained checkpoint.

    recompute : bool, default=False
        If True, uses gradient checkpointing to save memory at the cost of additional computation.

    graph_inject_col : bool, default=False
        Research option (docs/delevopment/Inject.md): add per-column SCM graph information to the column
        summaries of TF_col. The training forward then requires ``graph``.

    graph_inject_rel : bool, default=False
        Research option: add a bias derived from SCM column relations to the TF_row attention scores.

    graph_dim : int, default=128
        Size of the exported GNN node / pair representations used by the graph injection.

    graph_col_v2 : bool, default=False
        Research option: use query-side inducing-point FiLM, ``ColEmbedding`` exit residual, ``y_h``-contextualized
        ``same_y``, and random Haar-orthogonal SCM node IDs in TF_col injection.

    graph_rel_v2 : bool, default=False
        Research option: use ``max + mean`` column-pair pooling, per-block head weights, and ``CLS <-> token`` biases
        across all TF_row blocks (including the final CLS readout block).

    graph_order_cols : bool, default=False
        Research option: reorder columns before ``ColEmbedding`` so columns hosted by the same SCM node are
        contiguous (packing sibling observations into the same feature group).

    graph_col_dim : int, default=12
        Size of the exported column vectors (``col_x``): 12 for the full encoding, 9 for the inferable view.

    graph_y_col_x : bool, default=False
        Research option: also inject Y's own column vector into every column (see ``GraphInjector``).

    colssl_encoder : dict, optional
        Research option: config of a frozen self-supervised column encoder (``tabicl._colssl.ColumnEncoder``). The
        training forward then computes column and column-pair representations from the training rows of every
        table and injects them with ``ColInjector``; it requires ``col_d``. The encoder weights are part of the
        state dict but never trained (``requires_grad=False``). Exclusive with ``graph_inject_col/rel``.

    colssl_truth : dict, optional
        SCM truth task IDs and their col_dim and pair_dim for ColInjector. Exclusive with colssl_encoder.

    colssl_max_rows : int, default=512
        The encoder reads at most this many training rows (the first ones; prior rows are i.i.d.), as in its
        self-supervised training.
    """

    def __init__(
        self,
        max_classes: int = 10,
        num_quantiles: int = 999,
        embed_dim: int = 128,
        col_num_blocks: int = 3,
        col_nhead: int = 8,
        col_num_inds: int = 128,
        col_affine: bool = False,
        col_feature_group: Union[bool, Literal["same", "valid"]] = "same",
        col_feature_group_size: int = 3,
        col_target_aware: bool = True,
        col_ssmax: Union[
            bool,
            Literal[
                "none",
                "ssmax",
                "ssmax-mlp",
                "ssmax-mlp-elementwise",
                "qassmax-mlp",
                "qassmax-mlp-elementwise",
            ],
        ] = "qassmax-mlp-elementwise",
        row_num_blocks: int = 3,
        row_nhead: int = 8,
        row_num_cls: int = 4,
        row_rope_base: float = 100000,
        row_rope_interleaved: bool = True,
        icl_num_blocks: int = 12,
        icl_nhead: int = 8,
        icl_ssmax: Union[
            bool,
            Literal[
                "none",
                "ssmax",
                "ssmax-mlp",
                "ssmax-mlp-elementwise",
                "qassmax-mlp",
                "qassmax-mlp-elementwise",
            ],
        ] = "qassmax-mlp-elementwise",
        ff_factor: int = 2,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        zero_init: bool = True,
        recompute: bool = False,
        graph_inject_col: bool = False,
        graph_inject_rel: bool = False,
        graph_dim: int = 128,
        graph_col_v2: bool = False,
        graph_rel_v2: bool = False,
        graph_order_cols: bool = False,
        graph_col_dim: int = 12,
        graph_y_col_x: bool = False,
        colssl_encoder: Optional[dict] = None,
        colssl_max_rows: int = 512,
        colssl_truth: Optional[dict] = None,
    ):
        super().__init__()
        icl_dim = embed_dim * row_num_cls  # CLS tokens are concatenated for ICL

        # Determine task type
        if max_classes == 0:  # Regression
            if num_quantiles <= 0:
                raise ValueError("For regression (max_classes=0), num_quantiles must be greater than 0.")
            out_dim = num_quantiles
            self.quantile_dist = QuantileToDistribution(num_quantiles=num_quantiles)
        else:  # Classification
            out_dim = max_classes

        self.max_classes = max_classes
        self.num_quantiles = num_quantiles
        self.embed_dim = embed_dim
        self.col_num_blocks = col_num_blocks
        self.col_nhead = col_nhead
        self.col_num_inds = col_num_inds
        self.col_affine = col_affine
        self.col_feature_group = col_feature_group
        self.col_feature_group_size = col_feature_group_size
        self.col_target_aware = col_target_aware
        self.col_ssmax = col_ssmax
        self.row_num_blocks = row_num_blocks
        self.row_nhead = row_nhead
        self.row_num_cls = row_num_cls
        self.row_rope_base = row_rope_base
        self.row_rope_interleaved = row_rope_interleaved
        self.icl_num_blocks = icl_num_blocks
        self.icl_nhead = icl_nhead
        self.icl_ssmax = icl_ssmax
        self.ff_factor = ff_factor
        self.dropout = dropout
        self.activation = activation
        self.norm_first = norm_first
        self.bias_free_ln = bias_free_ln
        self.zero_init = zero_init

        self.col_embedder = ColEmbedding(
            embed_dim=embed_dim,
            num_blocks=col_num_blocks,
            nhead=col_nhead,
            num_inds=col_num_inds,
            dim_feedforward=embed_dim * ff_factor,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            affine=col_affine,
            feature_group=col_feature_group,
            feature_group_size=col_feature_group_size,
            target_aware=col_target_aware,
            max_classes=max_classes,
            reserve_cls_tokens=row_num_cls,
            ssmax=col_ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.row_interactor = RowInteraction(
            embed_dim=embed_dim,
            num_blocks=row_num_blocks,
            nhead=row_nhead,
            dim_feedforward=embed_dim * ff_factor,
            num_cls=row_num_cls,
            rope_base=row_rope_base,
            rope_interleaved=row_rope_interleaved,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.icl_predictor = ICLearning(
            out_dim=out_dim,
            max_classes=max_classes,
            d_model=icl_dim,
            num_blocks=icl_num_blocks,
            nhead=icl_nhead,
            dim_feedforward=icl_dim * ff_factor,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=icl_ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.graph_inject_col = graph_inject_col
        self.graph_inject_rel = graph_inject_rel
        self.graph_dim = graph_dim
        self.graph_col_v2 = graph_col_v2
        self.graph_rel_v2 = graph_rel_v2
        self.graph_order_cols = graph_order_cols
        self.uses_graph = graph_inject_col or graph_inject_rel or graph_order_cols
        if graph_inject_col or graph_inject_rel:
            self.graph_injector = GraphInjector(
                embed_dim=embed_dim,
                col_num_blocks=col_num_blocks,
                row_nhead=row_nhead,
                feature_group=col_feature_group,
                feature_group_size=col_feature_group_size,
                num_cls=row_num_cls,
                inject_col=graph_inject_col,
                inject_rel=graph_inject_rel,
                graph_dim=graph_dim,
                col_dim=graph_col_dim,
                row_num_blocks=row_num_blocks,
                col_v2=graph_col_v2,
                rel_v2=graph_rel_v2,
                y_col_x=graph_y_col_x,
            )
        else:
            self.graph_injector = None

        # Column-SSL injection: the frozen encoder lives inside the model, so checkpoints are self-contained and the
        # representations always follow the column order the model sees (no export / alignment)
        self.colssl_max_rows = colssl_max_rows
        self.colssl_shuffle = False  # control: set by the trainer / evaluation, not part of the config
        self.colssl_truth = colssl_truth
        self.col_encoder = None
        if colssl_truth is not None and colssl_encoder is not None:
            raise ValueError("colssl_truth and colssl_encoder are mutually exclusive.")
        if colssl_truth is not None or colssl_encoder is not None:
            if self.uses_graph:
                raise ValueError("Column-SSL injection cannot be combined with graph injection.")
            if colssl_encoder is not None:
                from tabicl._colssl._model import ColumnEncoder  # lazy: tabicl._colssl imports tabicl._model

                self.col_encoder = ColumnEncoder(**colssl_encoder)
                self.col_encoder.requires_grad_(False)
                col_dim, pair_dim = self.col_encoder.set_dim, self.col_encoder.pair_dim
            else:
                from tabicl._colssl import TRUTH_TASKS, truth_dims

                tasks = colssl_truth["tasks"]
                col_dim, pair_dim = truth_dims(tasks)
                if (colssl_truth["col_dim"], colssl_truth["pair_dim"]) != (col_dim, pair_dim):
                    raise ValueError("colssl_truth dimensions do not match its tasks.")
                slots = {TRUTH_TASKS[task][0] for task in tasks}
                self._truth_has_pair = "pair_z" in slots
                self._truth_has_column = bool(slots & {"col_h", "y_rel"})
            self.graph_injector = ColInjector(
                embed_dim=embed_dim,
                col_num_blocks=col_num_blocks,
                row_nhead=row_nhead,
                feature_group=col_feature_group,
                feature_group_size=col_feature_group_size,
                num_cls=row_num_cls,
                row_num_blocks=row_num_blocks,
                col_dim=col_dim,
                pair_dim=pair_dim,
            )

        # KV cache for efficient inference
        self._cache: Optional[TabICLCache] = None

    @property
    def has_cache(self) -> bool:
        """Check if a valid cache is stored."""
        return self._cache is not None and not self._cache.is_empty()

    def clear_cache(self) -> None:
        """Clear the stored cache."""
        self._cache = None

    @torch.no_grad()
    def _colssl_inputs(self, X: Tensor, y_train: Tensor, col_d: Tensor) -> Dict[str, Tensor]:
        """Column and column-pair representations of the frozen column encoder for ``ColInjector``.

        Parameters
        ----------
        X : Tensor of shape (B, T, H)
            Training rows first.

        y_train : Tensor of shape (B, train_size)

        col_d : Tensor of shape (B,)
            Number of real feature columns of every table.

        Returns
        -------
        dict of Tensor
            ``col_mask`` (B, H), ``col_h`` (B, H, set_dim), ``y_rel`` (B, H, pair_dim), ``pair_z`` (B, H, H, pair_dim).
        """
        _, _, H = X.shape
        n = min(y_train.shape[1], self.colssl_max_rows)  # test rows never reach the encoder
        # the encoder's own Y token is a max_classes one-hot: fold the classes of larger tables (inference only; the
        # backbone keeps the original labels and its hierarchical many-class path)
        y_enc = y_train[:, :n] % self.max_classes
        out = self.col_encoder(X[:, :n], y_enc, col_d)
        h, r = out["h"], out["r"]  # token 0 = Y, tokens 1..H = columns
        cols = {
            "col_mask": torch.arange(H, device=X.device)[None, :] < col_d[:, None],
            "col_h": h[:, 1:],
            "y_rel": r[:, 1:, 0],
            "pair_z": r[:, 1:, 1:],
        }
        return self._shuffle_colssl_inputs(cols)

    def _shuffle_colssl_inputs(self, cols: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if self.colssl_shuffle:
            cols = cols.copy()
            B, H = cols["col_mask"].shape
            device = cols["col_mask"].device
            # control: every table's representations go to randomly permuted columns (pairs follow), padding stays
            keys = torch.rand(B, H, device=device)
            keys = torch.where(cols["col_mask"], keys, 2.0 + torch.arange(H, device=device, dtype=keys.dtype))
            perm = keys.argsort(dim=1)
            for k in ("col_h", "y_rel"):
                cols[k] = cols[k].gather(1, perm[..., None].expand_as(cols[k]))
            p = cols["pair_z"].gather(1, perm[:, :, None, None].expand_as(cols["pair_z"]))
            cols["pair_z"] = p.gather(2, perm[:, None, :, None].expand_as(p))
        return cols

    def _train_forward(
        self,
        X: Tensor,
        y_train: Tensor,
        d: Optional[Tensor] = None,
        embed_with_test: bool = False,
        graph: Optional[Dict[str, Tensor]] = None,
        col_d: Optional[Tensor] = None,
        truth: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """Column-wise embedding -> row-wise interaction -> dataset-wise in-context learning for training.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)
            The first train_size positions contain training samples, and the remaining positions contain test samples.

        y_train : Tensor
            Training labels of shape (B, train_size) where:
             - B is the number of tables
             - train_size is the number of training samples provided for in-context learning

        d : Optional[Tensor], default=None
            The number of features per dataset.

        embed_with_test : bool, default=False
            If True, allow training samples to attend to test samples during embedding.

        graph : Optional[Dict[str, Tensor]], default=None
            Per-column SCM graph information padded to H columns (see ``GraphInjector.forward``). Required if and
            only if the model was built with graph injection.

        col_d : Optional[Tensor], default=None
            Number of real feature columns per table, required with ``colssl_encoder`` (``d`` itself is None in the
            v2 recipe, which treats padded columns as data).

        truth : dict of Tensor, optional
            Packed SCM labels from build_truth_batch, required with colssl_truth.

        Returns
        -------
        Tensor
            Predictions of shape (B, test_size, out_dim):

            - For regression (max_classes=0): out_dim = num_quantiles
            - For classification (max_classes>0): out_dim = max_classes
        """

        B, T, H = X.shape
        train_size = y_train.shape[1]
        assert train_size <= T, "Number of training samples exceeds total samples"

        # Check if d is provided and has the same length as the number of features
        if d is not None and len(d.unique()) == 1 and d[0] == H:
            d = None

        summaries, ind_films, col_residual, attn_bias = None, None, None, None
        if (graph is not None) != self.uses_graph:
            raise ValueError("graph must be given if and only if the model was built with graph options")
        if graph is not None:
            if self.graph_order_cols:
                X, graph = order_columns_by_node(X, graph)
            if self.graph_injector is not None:
                summaries, ind_films, col_residual, attn_bias = self.graph_injector(graph, H)
        if self.col_encoder is not None:
            if col_d is None:
                raise ValueError("A model with colssl_encoder needs col_d (the number of features per table).")
            cols = self._colssl_inputs(X, y_train, col_d)
            summaries, ind_films, col_residual, attn_bias = self.graph_injector(cols, H)

        if (truth is not None) != (self.colssl_truth is not None):
            raise ValueError("truth must be given if and only if the model was built with colssl_truth.")
        if truth is not None:
            cols = self._shuffle_colssl_inputs(truth)
            _, ind_films, col_residual, attn_bias = self.graph_injector(cols, H)
            # Biased projections can learn a constant from a zero input. Keep absent paths
            # at zero while retaining the autograd connections used by DDP.
            if not self._truth_has_column:
                ind_films = [film * 0 for film in ind_films]
                col_residual = col_residual * 0
            if not (self._truth_has_column and self._truth_has_pair):
                num_cls = self.graph_injector.num_cls
                gated_bias = []
                for bias in attn_bias:
                    feature_rows = torch.arange(bias.shape[-2], device=bias.device) >= num_cls
                    feature_cols = torch.arange(bias.shape[-1], device=bias.device) >= num_cls
                    pair = feature_rows[:, None] & feature_cols
                    gated_bias.append(bias * (pair if self._truth_has_pair else ~pair))
                attn_bias = gated_bias

        # Column-wise embedding -> Row-wise interaction
        representations = self.row_interactor(
            self.col_embedder(
                X,
                y_train=y_train,
                d=d,
                embed_with_test=embed_with_test,
                summaries=summaries,
                ind_films=ind_films,
                col_residual=col_residual,
            ),
            d=d,
            attn_bias=attn_bias,
        )

        # Dataset-wise in-context learning
        return self.icl_predictor(representations, y_train=y_train)

    @torch.no_grad()
    def _colssl_representations(
        self, X: Tensor, y_train: Tensor, embed_with_test: bool, inference_config: InferenceConfig
    ) -> Tensor:
        """Row representations of a column-SSL injected model at inference (real tables, no padded columns).

        The InferenceManagers of ColEmbedding / RowInteraction carry no injection terms, so the column and row stages
        run their training-style forward with the ColInjector outputs, one table (ensemble member) at a time and
        TF_row in row chunks whose broadcast attention bias stays around 2^28 elements. Feature shuffles need no
        special handling: every ensemble member is a full table whose columns the encoder sees in that order.

        Parameters
        ----------
        X : Tensor of shape (B, T, H)

        y_train : Tensor of shape (B, train_size)

        embed_with_test : bool

        inference_config : InferenceConfig
            Only ``COL_CONFIG.use_amp`` is used (autocast as in the regular inference managers).

        Returns
        -------
        Tensor
            Row representations of shape (B, T, C*E).
        """
        B, T, H = X.shape
        use_amp = dict(inference_config.COL_CONFIG).get("use_amp", True) and X.device.type != "cpu"
        col_d = torch.full((1,), H, device=X.device)
        row_chunk = max(1, 2**28 // (self.row_nhead * (H + self.row_num_cls) ** 2))  # bias (rows, nhead, H+C, H+C)
        reps = []
        with torch.autocast(device_type=X.device.type, enabled=use_amp):
            for b in range(B):
                Xb, yb = X[b : b + 1], y_train[b : b + 1]
                _, ind_films, col_residual, attn_bias = self.graph_injector(self._colssl_inputs(Xb, yb, col_d), H)
                emb = self.col_embedder._train_forward(
                    Xb, yb, None, embed_with_test, None, ind_films, col_residual
                )  # (1, T, G+C, E)
                reps.append(
                    torch.cat(
                        [
                            self.row_interactor._train_forward(emb[:, t : t + row_chunk], None, attn_bias)
                            for t in range(0, T, row_chunk)
                        ],
                        dim=1,
                    )
                )
        return torch.cat(reps)

    def _inference_forward(
        self,
        X: Tensor,
        y_train: Tensor,
        feature_shuffles: Optional[List[List[int]]] = None,
        embed_with_test: bool = False,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        inference_config: Optional[InferenceConfig] = None,
    ) -> Tensor:
        """Column-wise embedding -> row-wise interaction -> dataset-wise in-context learning.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)
            The first train_size positions contain training samples, and the remaining positions contain test samples.

        y_train : Tensor
            Training labels of shape (B, train_size) where:
             - B is the number of tables
             - train_size is the number of training samples provided for in-context learning

        feature_shuffles : Optional[List[List[int]]], default=None
            A list of feature shuffle patterns for each table in the batch.
            When provided, indicates that X contains the same table with different feature orders.
            In this case, column-wise embeddings are computed once and then shuffled accordingly.

        embed_with_test : bool, default=False
            If True, allow training samples to attend to test samples during embedding.

        return_logits : bool, default=True
            If True, return raw logits instead of probabilities.

        softmax_temperature : float, default=0.9
            Temperature for the softmax function.

        inference_config : Optional[InferenceConfig], default=None
            Inference configuration.

        Returns
        -------
        Tensor
            For regression (max_classes=0):
                Predictions of shape (B, test_size, num_quantiles), where test_size = T - train_size

            For classification (max_classes>0):
                If return_logits=True: Logits of shape (B, test_size, num_classes)
                If return_logits=False: Probabilities of shape (B, test_size, num_classes)
        """

        train_size = y_train.shape[1]
        assert train_size <= X.shape[1], "Number of training samples exceeds total samples"

        if inference_config is None:
            inference_config = InferenceConfig()

        # Column-wise embedding -> Row-wise interaction
        if self.col_encoder is not None:
            representations = self._colssl_representations(X, y_train, embed_with_test, inference_config)
        else:
            representations = self.row_interactor(
                self.col_embedder(
                    X,
                    y_train=y_train,
                    embed_with_test=embed_with_test,
                    feature_shuffles=feature_shuffles,
                    mgr_config=inference_config.COL_CONFIG,
                ),
                mgr_config=inference_config.ROW_CONFIG,
            )

        # Dataset-wise in-context learning
        out = self.icl_predictor(
            representations,
            y_train=y_train,
            return_logits=return_logits,
            softmax_temperature=softmax_temperature,
            mgr_config=inference_config.ICL_CONFIG,
        )

        return out

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        d: Optional[Tensor] = None,
        embed_with_test: bool = False,
        feature_shuffles: Optional[List[List[int]]] = None,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        inference_config: Optional[InferenceConfig] = None,
        graph: Optional[Dict[str, Tensor]] = None,
        col_d: Optional[Tensor] = None,
        truth: Optional[Dict[str, Tensor]] = None,
    ) -> Tensor:
        """Column-wise embedding -> row-wise interaction -> dataset-wise in-context learning.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)
            The first train_size positions contain training samples, and the remaining positions contain test samples.

        y_train : Tensor
            Training labels of shape (B, train_size) where:
             - B is the number of tables
             - train_size is the number of training samples provided for in-context learning

        d : Optional[Tensor], default=None
            The number of features per dataset. Used only in training mode.

        embed_with_test : bool, default=False
            If True, allow training samples to attend to test samples during embedding.

        feature_shuffles : Optional[List[List[int]]], default=None
            A list of feature shuffle patterns for each table in the batch. Used only in inference mode.
            When provided, indicates that X contains the same table with different feature orders.
            In this case, column-wise embeddings are computed once and then shuffled accordingly.

        return_logits : bool, default=True
            If True, return raw logits instead of probabilities. Used only in inference mode.

        softmax_temperature : float, default=0.9
            Temperature for the softmax function. Used only in inference mode.

        inference_config : Optional[InferenceConfig], default=None
            Inference configuration. Used only in inference mode.

        graph : Optional[Dict[str, Tensor]], default=None
            Per-column SCM graph information for graph injection (research option). Supported only in training
            mode; evaluate such a model with the training forward under ``torch.no_grad()``.

        col_d : Optional[Tensor], default=None
            Number of real feature columns per table for column-SSL injection (research option, training forward;
            inference tables have no padded columns and need none).

        truth : dict of Tensor, optional
            Packed SCM labels for the training forward of a model configured with colssl_truth.

        Returns
        -------
        Tensor
            For training mode:
                Predictions of shape (B, test_size, out_dim):

                - For regression (max_classes=0): out_dim = num_quantiles
                - For classification (max_classes>0): out_dim = max_classes

            For inference mode:
                For regression (max_classes=0):
                    Predictions of shape (B, test_size, num_quantiles)

                For classification (max_classes>0):
                    If return_logits=True: Logits of shape (B, test_size, num_classes)
                    If return_logits=False: Probabilities of shape (B, test_size, num_classes)
        """

        if self.training:
            out = self._train_forward(
                X, y_train, d=d, embed_with_test=embed_with_test, graph=graph, col_d=col_d, truth=truth
            )
        else:
            if truth is not None or self.colssl_truth is not None:
                raise NotImplementedError("SCM truth injection requires the training forward with labels.")
            if graph is not None or self.uses_graph:
                raise NotImplementedError("Graph injection is only supported in the training forward.")
            out = self._inference_forward(
                X,
                y_train,
                feature_shuffles=feature_shuffles,
                embed_with_test=embed_with_test,
                return_logits=return_logits,
                softmax_temperature=softmax_temperature,
                inference_config=inference_config,
            )

        return out

    def predict_stats(
        self,
        X: Tensor,
        y_train: Tensor,
        output_type: str = "mean",
        alphas: Optional[List[float]] = None,
        embed_with_test: bool = False,
        inference_config: InferenceConfig = None,
    ) -> Tensor:
        """Compute summary statistics from predicted quantiles.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)
            The first train_size positions contain training samples, and the remaining
            positions contain test samples.

        y_train : Tensor
            Training labels of shape (B, train_size) where:
             - B is the number of tables
             - train_size is the number of training samples provided for in-context learning

        output_type : str or list of str, default="mean"
            Determines the type of output to return. Supported values:
            - "mean": Mean of the predicted quantiles (fast, no tail modeling).
            - "variance": Variance of the predicted quantiles (fast, no tail modeling).
            - "median": Median via inverse CDF interpolation.
            - "quantiles": Specific quantiles via inverse CDF. Use `alphas` to specify levels.
            If a list, returns a dict with the requested statistics.

        alphas : Optional[List[float]], default=None
            Probability levels for quantile output. Only used when "quantiles" is in `output_type`.
            Default: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

        embed_with_test : bool, default=False
            If True, allow training samples to attend to test samples during embedding.

        inference_config : InferenceConfig
            Inference configuration.

        Returns
        -------
        Tensor or dict of Tensors
            - If `output_type` is a single string: returns the corresponding tensor.
            - If `output_type` is a list: returns a dict mapping names to tensors.

            Output shapes:

            - "mean", "variance", "median": (B, test_size)
            - "quantiles": (B, test_size, len(alphas))
            - "raw_quantiles": (B, test_size, num_quantiles), where `num_quantiles` denotes 
                the number of quantile levels configured in the model architecture.
        """
        assert self.max_classes == 0, "predict_stats is only applicable for regression tasks"

        raw_quantiles = self._inference_forward(
            X, y_train, embed_with_test=embed_with_test, inference_config=inference_config
        )  # (B, test_size, num_quantiles)

        dist = self.quantile_dist(raw_quantiles)
        raw_quantiles = dist.quantiles  # dist ensures that quantiles are monotonic

        output_type = [output_type] if isinstance(output_type, str) else output_type
        results = {}

        if "mean" in output_type:
            results["mean"] = raw_quantiles.mean(dim=-1)
        if "variance" in output_type:
            results["variance"] = raw_quantiles.var(dim=-1)
        if "median" in output_type:
            results["median"] = dist.icdf(
                alpha=torch.tensor(0.5, device=raw_quantiles.device, dtype=raw_quantiles.dtype)
            )
        if "quantiles" in output_type:
            if alphas is None:
                alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            results["quantiles"] = dist.icdf(
                alpha=torch.tensor(alphas, device=raw_quantiles.device, dtype=raw_quantiles.dtype)
            )
        if "raw_quantiles" in output_type:
            results["raw_quantiles"] = raw_quantiles

        if len(output_type) == 1:
            return results[output_type[0]]

        return results

    def forward_with_cache(
        self,
        X_train: Optional[Tensor] = None,
        y_train: Optional[Tensor] = None,
        X_test: Optional[Tensor] = None,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        use_cache: bool = False,
        store_cache: bool = True,
        cache: Optional[TabICLCache] = None,
        cache_mode: str = "kv",
        inference_config: Optional[InferenceConfig] = None,
    ) -> Optional[Tensor]:
        """Forward pass with caching support for efficient inference.

        This method enables caching of training data computations to speed up
        repeated inference on the same training context. Two caching modes are
        supported:

        - ``"kv"``: Cache KV projections from both column embedding and ICL
          transformer layers. Fastest inference but uses more memory.
        - ``"repr"``: Cache column embedding KV projections and row interaction
          outputs (representations with y_train baked in). Uses ~24x less memory
          for the ICL part, at the cost of re-running the ICL transformer.

        Exactly one of `use_cache` or `store_cache` must be True.

        When ``store_cache=True``:
        - Requires X_train and y_train to be provided
        - Processes training data and stores cached values in self._cache
        - If X_test is also provided, returns predictions for test samples
        - If X_test is None, returns None (cache-only mode)

        When ``use_cache=True``:
        - Requires X_test and a populated self._cache
        - Uses cached values for training data

        Parameters
        ----------
        X_train : Optional[Tensor], default=None
            Training input of shape (B, train_size, H). Required when store_cache=True.

        y_train : Optional[Tensor], default=None
            Training target of shape (B, train_size). Required when store_cache=True.

        X_test : Optional[Tensor], default=None
            Test input of shape (B, test_size, H). Required when use_cache=True and optional
            when store_cache=True.

        return_logits : bool, default=True
            If True, return raw logits instead of probabilities.

        softmax_temperature : float, default=0.9
            Temperature for the softmax function.

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        cache : Optional[TabICLCache], default=None
            External cache to use for inference. If provided, equivalent to
            setting use_cache=True and store_cache=False, but uses the provided
            cache instead of the model's internal self._cache.

        cache_mode : str, default="kv"
            Caching strategy: ``"kv"`` for KV projection caching, ``"repr"`` for
            representation caching. Ignored when ``use_cache=True`` (auto-detected
            from cache contents).

        inference_config : Optional[InferenceConfig], default=None
            Inference configuration.

        Returns
        -------
        Optional[Tensor]
            Predictions of shape (B, test_size, out_dim), or None if store_cache=True
            and X_test is not provided.

        Raises
        ------
        ValueError
            If use_cache == store_cache (exactly one must be True),
            if store_cache=True but X_train or y_train is None, or
            if use_cache=True but X_test is None or no cache exists.
        """

        if self.colssl_truth is not None:
            raise NotImplementedError("SCM truth injection requires the training forward with labels.")
        if cache is not None:
            use_cache = True
            store_cache = False
            self._cache = cache

        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")

        if cache_mode not in ("kv", "repr"):
            raise ValueError(f"cache_mode must be 'kv' or 'repr', got '{cache_mode}'")

        if inference_config is None:
            inference_config = InferenceConfig()

        # Auto-detect cache mode from cache contents
        if use_cache and self._cache is not None and self._cache.cache_type == "repr":
            cache_mode = "repr"

        if store_cache:
            if X_train is None or y_train is None:
                raise ValueError("X_train and y_train are required when store_cache=True")

            # Initialize cache based on training data
            num_classes = len(torch.unique(y_train[0])) if self.max_classes > 0 else 0
            self._cache = TabICLCache(train_shape=X_train.shape, num_classes=num_classes)

            if X_test is None:
                X = X_train
            else:
                X = torch.cat([X_train, X_test], dim=1)

        if use_cache:
            if X_test is None:
                raise ValueError("X_test is required when use_cache=True")

            if self._cache is None or self._cache.is_empty():
                raise ValueError("No cache available. Call with store_cache=True first.")

            X = X_test
            y_train = None

        # Column-wise embedding with cache support -> Row-wise interaction
        representations = self.row_interactor(
            self.col_embedder.forward_with_cache(
                X,
                col_cache=self._cache.col_cache,
                y_train=y_train,
                use_cache=use_cache,
                store_cache=store_cache,
                mgr_config=inference_config.COL_CONFIG,
            ),
            mgr_config=inference_config.ROW_CONFIG,
        )

        # Dataset-wise in-context learning
        if cache_mode == "repr":
            if store_cache:
                train_size = y_train.shape[1]
                # Bake y_train into train portion of representations
                representations = self.icl_predictor.prepare_repr_cache(representations, y_train)
                self._cache.row_repr = representations[:, :train_size]

                if X_test is None:
                    return None
            else:
                # Concatenate cached train representations with test representations
                train_repr = self._cache.row_repr
                train_size = train_repr.shape[1]
                representations = torch.cat([train_repr.to(representations.device), representations], dim=1)

            out = self.icl_predictor.forward_with_repr_cache(
                representations,
                train_size=train_size,
                num_classes=self._cache.num_classes,
                return_logits=return_logits,
                softmax_temperature=softmax_temperature,
                mgr_config=inference_config.ICL_CONFIG,
            )
        else:
            out = self.icl_predictor.forward_with_cache(
                representations,
                icl_cache=self._cache.icl_cache,
                y_train=y_train,
                num_classes=self._cache.num_classes,
                return_logits=return_logits,
                softmax_temperature=softmax_temperature,
                use_cache=use_cache,
                store_cache=store_cache,
                mgr_config=inference_config.ICL_CONFIG,
            )

            if X_test is None:
                return None

        return out

    def predict_stats_with_cache(
        self,
        X_train: Optional[Tensor] = None,
        y_train: Optional[Tensor] = None,
        X_test: Optional[Tensor] = None,
        output_type: str = "mean",
        alphas: Optional[List[float]] = None,
        use_cache: bool = False,
        store_cache: bool = True,
        cache: Optional[TabICLCache] = None,
        cache_mode: str = "kv",
        inference_config: Optional[InferenceConfig] = None,
    ) -> Optional[Tensor]:
        """Compute summary statistics from predicted quantiles with KV caching.

        Parameters
        ----------
        X_train : Optional[Tensor], default=None
            Training input of shape (B, train_size, H). Required when store_cache=True.

        y_train : Optional[Tensor], default=None
            Training target of shape (B, train_size). Required when store_cache=True.

        X_test : Optional[Tensor], default=None
            Test input of shape (B, test_size, H). Required when use_cache=True and
            optional when store_cache=True.

        output_type : str or list of str, default="mean"
            Determines the type of output to return. Supported values:
            - "mean": Mean of the predicted quantiles (fast, no tail modeling).
            - "variance": Variance of the predicted quantiles (fast, no tail modeling).
            - "median": Median via inverse CDF interpolation.
            - "quantiles": Specific quantiles via inverse CDF. Use `alphas` to specify levels.
            If a list, returns a dict with the requested statistics.

        alphas : Optional[List[float]], default=None
            Probability levels for quantile output. Only used when "quantiles" is in
            `output_type`. Default: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        cache : Optional[TabICLCache], default=None
            External cache to use for inference. If provided, equivalent to
            setting use_cache=True and store_cache=False.

        cache_mode : str, default="kv"
            Caching strategy: ``"kv"`` for KV projection caching, ``"repr"`` for
            representation caching. Ignored when ``use_cache=True`` (auto-detected
            from cache contents).

        inference_config : Optional[InferenceConfig], default=None
            Inference configuration.

        Returns
        -------
        Tensor or dict of Tensors or None
            None if store_cache=True and X_test is not provided. Otherwise:

            - If `output_type` is a single string: returns the corresponding tensor.
            - If `output_type` is a list: returns a dict mapping names to tensors.

            Output shapes:

            - "mean", "variance", "median": (B, test_size)
            - "quantiles": (B, test_size, len(alphas))
            - "raw_quantiles": (B, test_size, num_quantiles), where `num_quantiles` denotes 
                the number of quantile levels configured in the model architecture.
        """
        assert self.max_classes == 0, "predict_stats_with_cache is only applicable for regression tasks"

        raw_quantiles = self.forward_with_cache(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            use_cache=use_cache,
            store_cache=store_cache,
            cache=cache,
            cache_mode=cache_mode,
            inference_config=inference_config,
        )

        if raw_quantiles is None:
            return None

        dist = self.quantile_dist(raw_quantiles)
        raw_quantiles = dist.quantiles

        output_type = [output_type] if isinstance(output_type, str) else output_type
        results = {}

        if "mean" in output_type:
            results["mean"] = raw_quantiles.mean(dim=-1)
        if "variance" in output_type:
            results["variance"] = raw_quantiles.var(dim=-1)
        if "median" in output_type:
            results["median"] = dist.icdf(
                alpha=torch.tensor(0.5, device=raw_quantiles.device, dtype=raw_quantiles.dtype)
            )
        if "quantiles" in output_type:
            if alphas is None:
                alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            results["quantiles"] = dist.icdf(
                alpha=torch.tensor(alphas, device=raw_quantiles.device, dtype=raw_quantiles.dtype)
            )
        if "raw_quantiles" in output_type:
            results["raw_quantiles"] = raw_quantiles

        if len(output_type) == 1:
            return results[output_type[0]]

        return results
