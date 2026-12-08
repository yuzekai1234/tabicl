"""Column encoder for self-supervised column / column-pair tasks (docs/delevopment/col_ssl_tasks.csv).

The encoder is built from TabICL's own TF_col and TF_row so that it can start from a pretrained checkpoint, but it
keeps one token per column and returns column and column-pair representations instead of row CLS vectors:

1. TF_col (``ColEmbedding``) without feature grouping: every column is its own set, target-aware as in TabICL;
2. TF_row over ``[CLS x C, Y, col_1 .. col_H]`` in every row, keeping all token outputs (no CLS readout);
3. column vectors ``h``: TF_row tokens mean-pooled over rows, then a few column-set transformer blocks without
   positional encoding (permutation-equivariant over columns);
4. pair vectors ``r_ij = MLP([h_i + h_j, h_i * h_j, B_ij])``, where ``B_ij`` is a row-pooled low-rank correlation of
   the TF_row tokens of columns i and j (a learnable HSIC-like dependence statistic, see ``ColumnEncoder.forward``).

Only training rows are used: the encoder sees ``X[:n_train]`` and ``y_train``, which is what is available when the
representations are later computed for injection. Token 0 is always Y, tokens 1..d the feature columns.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from tabicl._model.embedding import ColEmbedding
from tabicl._model.encoders import Encoder
from tabicl._model.layers import MultiheadAttentionBlock, OneHotAndLinear

from ._tasks import TaskSpec

# Prefixes (inside ColumnEncoder) of the modules that are copied from a TabICL checkpoint
PRETRAINED_PREFIXES = ("col_embedder.", "y_encoder.", "cls_tokens", "tf_row.", "row_out_ln.")


class ColumnEncoder(nn.Module):
    """TabICL-based encoder producing per-column and per-column-pair representations of a table.

    Parameters
    ----------
    max_classes : int, default=10
        Number of classes of the target-aware Y embedding (classification only).

    embed_dim : int, default=128
        Embedding dimension of TF_col / TF_row (must match the TabICL checkpoint).

    col_num_blocks, col_nhead, col_num_inds : int
        TF_col size (ISAB blocks, heads, inducing points).

    col_ssmax : bool or str, default="qassmax-mlp-elementwise"
        Scalable softmax of TF_col (as in ``TabICL``).

    row_num_blocks, row_nhead, row_num_cls : int
        TF_row size. The ``row_num_cls`` CLS tokens are kept in the row sequence (as in TabICL, so the pretrained
        blocks see the inputs they were trained with) but their outputs are not used.

    row_rope : bool, default=True
        Use TF_row's rotary position encoding over column positions. TabICL relies on it to tell apart identical
        columns; the encoder outputs are then not exactly permutation-equivariant, which the column-permutation
        augmentation of the training loop compensates for.

    row_rope_base : float, default=100000

    row_rope_interleaved : bool, default=False

    ff_factor : int, default=2
        Feedforward width factor of all transformer blocks.

    set_num_blocks : int, default=3
        Number of column-set transformer blocks after row pooling (no positional encoding).

    set_dim : int, default=256
        Width of the column-set transformer and of the column representation ``h``.

    set_nhead : int, default=8

    pair_rank : int, default=32
        Rank r of the row-pooled pair statistic ``B_ij``; 0 drops ``B_ij`` (ablation).

    pair_dim : int, default=128
        Size of the pair representation ``r_ij``.

    norm_first : bool, default=True

    bias_free_ln : bool, default=False

    recompute : bool, default=False
        Gradient checkpointing of TF_col and TF_row blocks.
    """

    def __init__(
        self,
        max_classes: int = 10,
        embed_dim: int = 128,
        col_num_blocks: int = 3,
        col_nhead: int = 8,
        col_num_inds: int = 128,
        col_ssmax: Union[bool, str] = "qassmax-mlp-elementwise",
        row_num_blocks: int = 3,
        row_nhead: int = 8,
        row_num_cls: int = 4,
        row_rope: bool = True,
        row_rope_base: float = 100000,
        row_rope_interleaved: bool = False,
        ff_factor: int = 2,
        set_num_blocks: int = 3,
        set_dim: int = 256,
        set_nhead: int = 8,
        pair_rank: int = 32,
        pair_dim: int = 128,
        norm_first: bool = True,
        bias_free_ln: bool = False,
        recompute: bool = False,
    ) -> None:
        super().__init__()
        self.config = dict(
            max_classes=max_classes,
            embed_dim=embed_dim,
            col_num_blocks=col_num_blocks,
            col_nhead=col_nhead,
            col_num_inds=col_num_inds,
            col_ssmax=col_ssmax,
            row_num_blocks=row_num_blocks,
            row_nhead=row_nhead,
            row_num_cls=row_num_cls,
            row_rope=row_rope,
            row_rope_base=row_rope_base,
            row_rope_interleaved=row_rope_interleaved,
            ff_factor=ff_factor,
            set_num_blocks=set_num_blocks,
            set_dim=set_dim,
            set_nhead=set_nhead,
            pair_rank=pair_rank,
            pair_dim=pair_dim,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            recompute=recompute,
        )
        if max_classes <= 0:
            raise ValueError("ColumnEncoder supports classification priors only (max_classes > 0).")
        self.embed_dim = embed_dim
        self.row_num_cls = row_num_cls
        self.row_rope = row_rope
        self.set_dim = set_dim
        self.pair_dim = pair_dim
        self.recompute = recompute

        # TF_col: one set per column (no feature grouping, so every column keeps its own token), target-aware
        self.col_embedder = ColEmbedding(
            embed_dim=embed_dim,
            num_blocks=col_num_blocks,
            nhead=col_nhead,
            dim_feedforward=embed_dim * ff_factor,
            num_inds=col_num_inds,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            affine=False,
            feature_group=False,
            target_aware=True,
            max_classes=max_classes,
            reserve_cls_tokens=0,
            ssmax=col_ssmax,
            zero_init=False,
            recompute=recompute,
        )

        # Y token of TF_row: Y is not a TabICL column, but pair tasks with Y (C1, C1b) need it as a sequence member
        self.y_encoder = OneHotAndLinear(max_classes, embed_dim)
        self.y_type = nn.Parameter(torch.empty(embed_dim))
        nn.init.trunc_normal_(self.y_type, std=0.02)

        # TF_row with all token outputs kept
        self.cls_tokens = nn.Parameter(torch.empty(row_num_cls, embed_dim))
        nn.init.trunc_normal_(self.cls_tokens, std=0.02)
        self.tf_row = Encoder(
            num_blocks=row_num_blocks,
            d_model=embed_dim,
            nhead=row_nhead,
            dim_feedforward=embed_dim * ff_factor,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            use_rope=True,
            rope_base=row_rope_base,
            rope_interleaved=row_rope_interleaved,
            zero_init=False,
        )
        self.row_out_ln = nn.LayerNorm(embed_dim, bias=not bias_free_ln) if norm_first else nn.Identity()

        # Column-set transformer over the row-pooled tokens: no positional encoding, so it is equivariant
        self.set_in = nn.Linear(embed_dim, set_dim)
        self.set_blocks = nn.ModuleList(
            [
                MultiheadAttentionBlock(
                    d_model=set_dim,
                    nhead=set_nhead,
                    dim_feedforward=set_dim * ff_factor,
                    norm_first=True,
                    bias_free_ln=bias_free_ln,
                    zero_init=True,
                )
                for _ in range(set_num_blocks)
            ]
        )
        self.set_out_ln = nn.LayerNorm(set_dim, bias=not bias_free_ln)

        # Pair readout (pair_rank = 0: ablation without the row-pooled statistic B_ij)
        self.pair_rank = pair_rank
        self.pair_proj = nn.Linear(embed_dim, pair_rank, bias=False) if pair_rank > 0 else None
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * set_dim + pair_rank, 2 * pair_dim),
            nn.GELU(),
            nn.Linear(2 * pair_dim, pair_dim),
        )
        self.pair_out_ln = nn.LayerNorm(pair_dim, bias=not bias_free_ln)

    # ---- construction from a TabICL checkpoint

    @classmethod
    def from_tabicl_checkpoint(cls, path: Union[str, Path], **overrides) -> "ColumnEncoder":
        """Builds an encoder with the TF_col / TF_row sizes of a TabICL checkpoint and copies their weights.

        Parameters
        ----------
        path : str or Path
            TabICL training checkpoint (``step-N.ckpt`` with ``config`` and ``state_dict``).

        **overrides
            Encoder-only options (``set_dim``, ``pair_rank``, ``row_rope``, ...).

        Returns
        -------
        ColumnEncoder
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if not cfg.get("col_target_aware", True) or cfg.get("col_affine", False):
            raise ValueError("Only target-aware TabICL checkpoints without affine column embedding are supported.")
        kwargs = dict(
            max_classes=cfg["max_classes"],
            embed_dim=cfg["embed_dim"],
            col_num_blocks=cfg["col_num_blocks"],
            col_nhead=cfg["col_nhead"],
            col_num_inds=cfg["col_num_inds"],
            col_ssmax=cfg["col_ssmax"],
            row_num_blocks=cfg["row_num_blocks"],
            row_nhead=cfg["row_nhead"],
            row_num_cls=cfg["row_num_cls"],
            row_rope_base=cfg["row_rope_base"],
            row_rope_interleaved=cfg["row_rope_interleaved"],
            ff_factor=cfg["ff_factor"],
            norm_first=cfg["norm_first"],
            bias_free_ln=cfg.get("bias_free_ln", False),
        )
        kwargs.update(overrides)
        encoder = cls(**kwargs)
        encoder.load_tabicl_weights(ckpt["state_dict"])
        return encoder

    def load_tabicl_weights(self, state_dict: Dict[str, Tensor]) -> List[str]:
        """Copies TF_col, the target embedding and TF_row from a TabICL state dict.

        TabICL v2 groups three columns per TF_col token (``in_linear`` takes 3 inputs). Without grouping the input is
        a single value, so the 3 input weights are summed: a single column ``x`` is embedded as the grouped token
        ``[x, x, x]`` would be. The Y token of TF_row starts from TF_col's target embedding.

        Parameters
        ----------
        state_dict : dict of Tensor
            ``TabICL.state_dict()``.

        Returns
        -------
        list of str
            Parameters left at their initialization (the encoder-only modules).
        """
        mapped: Dict[str, Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("col_embedder."):
                if k == "col_embedder.in_linear.weight":
                    v = v.sum(dim=1, keepdim=True)
                mapped[k] = v
                if k.startswith("col_embedder.y_encoder."):
                    mapped["y_encoder." + k[len("col_embedder.y_encoder.") :]] = v
            elif k.startswith("row_interactor.tf_row."):
                mapped["tf_row." + k[len("row_interactor.tf_row.") :]] = v
            elif k == "row_interactor.cls_tokens":
                mapped["cls_tokens"] = v
            elif k.startswith("row_interactor.out_ln."):
                mapped["row_out_ln." + k[len("row_interactor.out_ln.") :]] = v

        own = self.state_dict()
        bad = [k for k, v in mapped.items() if k not in own or own[k].shape != v.shape]
        if bad:
            raise RuntimeError(f"TabICL checkpoint does not match the encoder: {bad[:10]}")
        missing, _ = self.load_state_dict(mapped, strict=False)
        not_copied = [k for k in missing if k.startswith(PRETRAINED_PREFIXES)]
        if not_copied:
            raise RuntimeError(f"Pretrained modules missing from the checkpoint: {not_copied[:10]}")
        return list(missing)

    # ---- forward

    def _row_block(self, block: nn.Module, seq: Tensor, key_mask: Tensor, rope) -> Tensor:
        if self.recompute and torch.is_grad_enabled():
            return checkpoint(partial(block, key_padding_mask=key_mask, rope=rope), seq, use_reentrant=False)
        return block(seq, key_padding_mask=key_mask, rope=rope)

    def forward(self, X: Tensor, y: Tensor, d: Tensor) -> Dict[str, Tensor]:
        """Encodes the training rows of a batch of tables.

        Parameters
        ----------
        X : Tensor of shape (B, n, H)
            Training rows only, columns zero-padded beyond ``d``.

        y : Tensor of shape (B, n)
            Class indices of the training rows.

        d : Tensor of shape (B,)
            Number of feature columns of every table.

        Returns
        -------
        dict of Tensor
            ``h`` (B, N, set_dim) column representations, ``r`` (B, N, N, pair_dim) symmetric pair representations and
            ``token_mask`` (B, N) bool, with N = H + 1 tokens: token 0 is Y, tokens 1..d the feature columns.
        """
        B, n, H = X.shape
        C, E = self.row_num_cls, self.embed_dim
        col_valid = torch.arange(H, device=X.device)[None, :] < d[:, None]  # (B, H)
        token_valid = torch.cat([col_valid.new_ones(B, 1), col_valid], dim=1)  # (B, N)

        # TF_col; the d path only embeds the real columns (padded ones stay zero)
        emb = self.col_embedder._train_forward(X, y, d=d)  # (B, n, H, E)

        # TF_row over [CLS, Y, columns] in every row
        y_tok = self.y_encoder(y) + self.y_type  # (B, n, E)
        seq = torch.cat(
            [
                self.cls_tokens.expand(B, n, C, E).to(emb.dtype),
                y_tok.unsqueeze(2).to(emb.dtype),
                emb,
            ],
            dim=2,
        )  # (B, n, C + N, E)
        key_mask = torch.cat([col_valid.new_zeros(B, C + 1), ~col_valid], dim=1)
        key_mask = key_mask[:, None, :].expand(B, n, -1).contiguous()  # True = padded column
        rope = self.tf_row.rope if self.row_rope else None
        for block in self.tf_row.blocks:
            seq = self._row_block(block, seq, key_mask, rope)
        u = self.row_out_ln(seq[:, :, C:])  # (B, n, N, E)

        # Column vectors: pool over rows, then let columns see each other without positions
        x = self.set_in(u.mean(dim=1))  # (B, N, set_dim)
        set_mask = ~token_valid
        for block in self.set_blocks:
            x = block(x, key_padding_mask=set_mask)
        h = self.set_out_ln(x)

        # Pair statistic B_ij: correlation over rows of r learned projections of the two tokens. Hop distance and
        # direct-effect strength are about how strongly two columns depend on each other; h_i and h_j are pooled
        # separately, so their joint behaviour over the same rows is easier to read from this second-order term.
        hi, hj = h[:, :, None], h[:, None, :]
        feats = [hi + hj, hi * hj]  # symmetric in (i, j)
        if self.pair_proj is not None:
            with torch.autocast(device_type=X.device.type, enabled=False):
                a = self.pair_proj(u.float())  # (B, n, N, r)
                a = a - a.mean(dim=1, keepdim=True)
                cov = torch.einsum("btir,btjr->bijr", a, a) / n  # (B, N, N, r)
                std = (a.square().mean(dim=1) + 1e-6).sqrt()  # (B, N, r); constant columns give B_ij ~ 0
                corr = cov / (std[:, :, None] * std[:, None, :])
            feats.append(corr.to(h.dtype))
        feat = torch.cat(feats, dim=-1)
        r = self.pair_out_ln(self.pair_mlp(feat))  # (B, N, N, pair_dim)

        return {"h": h, "r": r, "token_mask": token_valid}


class ColSSL(nn.Module):
    """Column encoder with one linear head per SSL task.

    The heads are linear so that what the tasks need is linearly readable from ``h`` / ``r``, which are the
    representations exported for injection.

    Parameters
    ----------
    encoder : ColumnEncoder

    tasks : list of TaskSpec
        Column tasks read ``h``, pair tasks read ``r``.
    """

    def __init__(self, encoder: ColumnEncoder, tasks: List[TaskSpec]) -> None:
        super().__init__()
        self.encoder = encoder
        self.tasks = list(tasks)
        self.heads = nn.ModuleDict(
            {
                t.key: nn.Linear(encoder.set_dim if t.level == "col" else encoder.pair_dim, t.n_out)
                for t in self.tasks
            }
        )

    def forward(self, X: Tensor, y: Tensor, d: Tensor) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
        """
        Returns
        -------
        out : dict of Tensor
            Encoder outputs (see ``ColumnEncoder.forward``).

        logits : dict of Tensor
            Per task: (B, N, n_out) for column tasks, (B, N, N, n_out) for pair tasks.
        """
        out = self.encoder(X, y, d)
        logits = {t.key: self.heads[t.key](out["h"] if t.level == "col" else out["r"]) for t in self.tasks}
        return out, logits

    def freeze_backbone(self) -> int:
        """Freezes the modules copied from TabICL and the Y-token type vector, so only the readout trains.

        With every TF_row input frozen, autograd keeps no TF_col / TF_row activations, which also makes the forward
        cheaper. Returns the number of frozen parameters.
        """
        prefixes = tuple("encoder." + p for p in PRETRAINED_PREFIXES) + ("encoder.y_type",)
        n = 0
        for name, p in self.named_parameters():
            if name.startswith(prefixes):
                p.requires_grad_(False)
                n += p.numel()
        return n

    def param_groups(self, lr: float, backbone_lr: Optional[float], weight_decay: float) -> List[dict]:
        """AdamW parameter groups: pretrained TF_col / TF_row at ``backbone_lr``, everything else at ``lr``.

        Biases, norms and other 1-d parameters get no weight decay.
        """
        groups: Dict[tuple, List[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            pretrained = backbone_lr is not None and name.startswith(
                tuple("encoder." + prefix for prefix in PRETRAINED_PREFIXES)
            )
            key = (backbone_lr if pretrained else lr, weight_decay if p.ndim >= 2 else 0.0)
            groups.setdefault(key, []).append(p)
        return [dict(params=ps, lr=k[0], weight_decay=k[1], base_lr=k[0]) for k, ps in groups.items()]

    def checkpoint_dict(self) -> dict:
        """Everything needed to rebuild the model (see ``load_col_ssl``)."""
        return {
            "encoder_config": dict(self.encoder.config),
            "tasks": [asdict(t) for t in self.tasks],
            "state_dict": self.state_dict(),
        }


def load_col_ssl(path: Union[str, Path], map_location: str = "cpu") -> tuple[ColSSL, dict]:
    """Rebuilds a ``ColSSL`` model from a checkpoint written by ``scripts/train_col_ssl.py``.

    Returns
    -------
    model : ColSSL

    ckpt : dict
        The full checkpoint (training args, step, ...).
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    tasks = [TaskSpec(**t) for t in ckpt["tasks"]]
    model = ColSSL(ColumnEncoder(**ckpt["encoder_config"]), tasks)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt
