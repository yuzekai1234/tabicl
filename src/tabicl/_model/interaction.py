from __future__ import annotations

from typing import List, Optional, Union
from functools import partial
from collections import OrderedDict

import torch
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint

from .encoders import Encoder
from .inference import InferenceManager
from .inference_config import MgrConfig, InferenceConfig


class RowInteraction(nn.Module):
    """Context-aware row-wise interaction.

    This module captures interactions between features within each row using a transformer
    encoder with rotary positional encoding. It prepends learnable class tokens to the
    learned feature embeddings and uses these tokens to aggregate information.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension.

    num_blocks : int
        Number of blocks used in the encoder.

    nhead : int
        Number of attention heads of the encoder.

    dim_feedforward : int
        Dimension of the feedforward network of the encoder.

    num_cls : int, default=4
        Number of learnable CLS tokens to prepend to the feature embeddings. The outputs
        of these CLS tokens are concatenated for the final representation per row.

    rope_base : float, default=100000
        Base scaling factor for rotary position encoding.

    rope_interleaved : bool, default=True
        If True, uses interleaved rotation where dimension pairs are (0,1), (2,3), etc.
        If False, uses non-interleaved rotation where the embedding is split into
        first half [0:d//2] and second half [d//2:d].

    dropout : float, default=0.0
        Dropout probability used in the encoder.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable.

    norm_first : bool, default=True
        If True, uses pre-norm architecture (LayerNorm before attention and feedforward).

    bias_free_ln : bool, default=False
        If True, removes bias from all LayerNorm layers.

    recompute : bool, default=False
        If True, uses gradient checkpointing to save memory at the cost of additional computation.
    """

    def __init__(
        self,
        embed_dim: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        num_cls: int = 4,
        rope_base: float = 100000,
        rope_interleaved: bool = True,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        zero_init: bool = True,
        recompute: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.num_cls = num_cls
        self.norm_first = norm_first
        self.recompute = recompute

        self.tf_row = Encoder(
            num_blocks=num_blocks,
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            use_rope=True,
            rope_base=rope_base,
            rope_interleaved=rope_interleaved,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.cls_tokens = nn.Parameter(torch.empty(num_cls, embed_dim))
        nn.init.trunc_normal_(self.cls_tokens, std=0.02)

        self.out_ln = nn.LayerNorm(embed_dim, bias=not bias_free_ln) if norm_first else nn.Identity()
        self.inference_mgr = InferenceManager(enc_name="tf_row", out_dim=embed_dim * self.num_cls, out_no_seq=True)

    def _aggregate_embeddings(
        self,
        embeddings: Tensor,
        key_mask: Optional[Tensor] = None,
        attn_bias: Optional[Union[Tensor, List[Tensor]]] = None,
    ) -> Tensor:
        """Process a batch of rows through a transformer encoder.

        This method:

        1. Processes embeddings through the transformer
        2. Extracts only the class token representations and applies normalization if pre-norm
        3. Concatenates the class tokens into a single vector per row

        Parameters
        ----------
        embeddings : Tensor
            Feature embeddings of shape (B, T, H+C, E) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features
             - C is the number of class tokens
             - E is the embedding dimension

        key_mask : Optional[Tensor], default=None
            Boolean mask of shape (B, T, H+C) where True indicates positions
            to ignore during attention (empty feature slots).

        attn_bias : Optional[Tensor or list of Tensor], default=None
            Per-head bias of the attention scores shared by all rows of a table (graph information, see
            ``graph_inject.py``). Either a single (B, nhead, H+C, H+C) tensor used by the blocks before the last
            (v1, where CLS biases are zero), or one tensor per block: (B, nhead, H+C, H+C) for ``blocks[:-1]`` and
            (B, nhead, C, H+C) for ``blocks[-1]`` (v2, including CLS <-> token biases).

        Returns
        -------
        Tensor
            Flattened class token outputs of shape (B*T, C*E).
        """
        rope = self.tf_row.rope
        B, T = embeddings.shape[:2]

        if isinstance(attn_bias, list):
            if len(attn_bias) != len(self.tf_row.blocks):
                raise ValueError(f"Expected {len(self.tf_row.blocks)} row attention biases, got {len(attn_bias)}")
            block_masks = [b.unsqueeze(1).expand(B, T, *b.shape[1:]) for b in attn_bias[:-1]]
            last_mask = attn_bias[-1].unsqueeze(1).expand(B, T, *attn_bias[-1].shape[1:])
        elif attn_bias is not None:
            shared = attn_bias.unsqueeze(1).expand(B, T, *attn_bias.shape[1:])  # (B, T, nhead, H+C, H+C)
            block_masks = [shared] * (len(self.tf_row.blocks) - 1)
            last_mask = None
        else:
            block_masks = [None] * (len(self.tf_row.blocks) - 1)
            last_mask = None

        # Process all blocks except the last
        if self.recompute:
            for block, mask in zip(self.tf_row.blocks[:-1], block_masks):
                embeddings = checkpoint(
                    partial(block, key_padding_mask=key_mask, attn_mask=mask, rope=rope),
                    embeddings,
                    use_reentrant=False,
                )
        else:
            for block, mask in zip(self.tf_row.blocks[:-1], block_masks):
                embeddings = block(embeddings, key_padding_mask=key_mask, attn_mask=mask, rope=rope)

        # Last block: q = CLS tokens, k/v = full sequence
        last_block = self.tf_row.blocks[-1]
        if self.recompute:
            cls_outputs = checkpoint(
                lambda emb: last_block(
                    q=emb[..., : self.num_cls, :],
                    k=emb,
                    v=emb,
                    key_padding_mask=key_mask,
                    attn_mask=last_mask,
                    rope=rope,
                ),
                embeddings,
                use_reentrant=False,
            )
        else:
            cls_outputs = last_block(
                q=embeddings[..., : self.num_cls, :],
                k=embeddings,
                v=embeddings,
                key_padding_mask=key_mask,
                attn_mask=last_mask,
                rope=rope,
            )
        del embeddings
        cls_outputs = self.out_ln(cls_outputs)

        return cls_outputs.flatten(-2)  # (B, T, C*E)

    def _train_forward(
        self,
        embeddings: Tensor,
        d: Optional[Tensor] = None,
        attn_bias: Optional[Union[Tensor, List[Tensor]]] = None,
    ) -> Tensor:
        """Transform feature embeddings into row representations for training.

        Parameters
        ----------
        embeddings : Tensor
            Feature embeddings of shape (B, T, H+C, E) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features
             - C is the number of class tokens
             - E is the embedding dimension

        d : Optional[Tensor], default=None
            The number of features per dataset. Used only in training mode.

        Returns
        -------
        Tensor
            Row representations of shape (B, T, C*E) where C is the number of class tokens.
        """

        B, T, HC, E = embeddings.shape
        device = embeddings.device

        cls_tokens = self.cls_tokens.expand(B, T, self.num_cls, self.embed_dim)
        # When col embedding is frozen (partial freezing, see #128), embeddings is a
        # no-grad view whose in-place mutation would conflict with autograd. Detach
        # gives a fresh autograd leaf sharing the same storage — zero-copy.
        if torch.is_grad_enabled() and not embeddings.requires_grad:
            embeddings = embeddings.detach()
        embeddings[:, :, : self.num_cls] = cls_tokens.to(device)

        # Create mask to prevent from attending to empty features
        if d is None:
            key_mask = None
        else:
            d = d + self.num_cls
            indices = torch.arange(HC, device=device).view(1, 1, HC).expand(B, T, HC)
            key_mask = indices >= d.view(B, 1, 1)  # (B, T, HC)

        representations = self._aggregate_embeddings(embeddings, key_mask, attn_bias)  # (B, T, C*E)

        return representations  # (B, T, C*E)

    def _inference_forward(self, embeddings: Tensor, mgr_config: MgrConfig = None) -> Tensor:
        """Transform feature embeddings into row representations for inference.

        Parameters
        ----------
        embeddings : Tensor
            Feature embeddings of shape (B, T, H+C, E) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features
             - C is the number of class tokens
             - E is the embedding dimension

        mgr_config : MgrConfig, default=None
            Configuration for InferenceManager.

        Returns
        -------
        Tensor
            Row representations of shape (B, T, C*E) where C is the number of class tokens.
        """
        # Configure inference parameters
        if mgr_config is None:
            mgr_config = InferenceConfig().ROW_CONFIG
        self.inference_mgr.configure(**mgr_config)

        B, T = embeddings.shape[:2]
        cls_tokens = self.cls_tokens.expand(B, T, self.num_cls, self.embed_dim)
        # When col embedding is frozen (partial freezing, see #128), embeddings is a
        # no-grad view whose in-place mutation would conflict with autograd. Detach
        # gives a fresh autograd leaf sharing the same storage — zero-copy.
        if torch.is_grad_enabled() and not embeddings.requires_grad:
            embeddings = embeddings.detach()
        embeddings[:, :, : self.num_cls] = cls_tokens.to(embeddings.device)
        representations = self.inference_mgr(
            self._aggregate_embeddings, inputs=OrderedDict([("embeddings", embeddings)])
        )

        return representations  # (B, T, C*E)

    def forward(
        self,
        embeddings: Tensor,
        d: Optional[Tensor] = None,
        mgr_config: MgrConfig = None,
        attn_bias: Optional[Union[Tensor, List[Tensor]]] = None,
    ) -> Tensor:
        """Transform feature embeddings into row representations.

        Parameters
        ----------
        embeddings : Tensor
            Feature embeddings of shape (B, T, H+C, E) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features
             - C is the number of class tokens
             - E is the embedding dimension

        d : Optional[Tensor], default=None
            The number of features per dataset. Used only in training mode.

        mgr_config : MgrConfig, default=None
            Configuration for InferenceManager. Used only in inference mode.

        attn_bias : Optional[Tensor or list of Tensor], default=None
            Per-head attention bias (single tensor or one tensor per block) from graph information. Used only in
            training mode.

        Returns
        -------
        Tensor
            Row representations of shape (B, T, C*E) where C is the number of class tokens.
        """

        if self.training:
            representations = self._train_forward(embeddings, d, attn_bias)
        else:
            if attn_bias is not None:
                raise NotImplementedError("Graph injection is only supported in the training forward.")
            representations = self._inference_forward(embeddings, mgr_config)

        return representations  # (B, T, C*E)
