"""Query-conditioned residual reads from a full, shallow row memory.

This reader is independent of the pretrained head. Unlike state transport, it
never represents an inactive row as a deep hidden state. Keys and values are
projected once, at fixed width, from the original support and shared across
read depths. Only active supports and queries traverse TabICL's ICL blocks.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._transport import _gather
from .learning import ICLearning


class ResidualReader(nn.Module):
    """Read the difference between all-row and active-only evidence.

    Parameters
    ----------
    dim : int
        Width of each row state.
    depths : sequence of int
        Zero-based blocks before which to inject evidence. Must be nonempty.
    heads, width : int
        Number of memory heads, and channels per head, shared by all depths.
    """

    def __init__(self, dim: int, depths: tuple[int, ...], heads: int = 4, width: int = 32):
        super().__init__()
        if not depths or min(depths) < 0 or sorted(set(depths)) != list(depths) or min(heads, width) < 1:
            raise ValueError("Expected increasing retrieval depths and positive dimensions")
        self.config = dict(dim=dim, depths=tuple(depths), heads=heads, width=width)
        self.heads, self.width = heads, width
        size = width * heads
        # A tied projection starts close to a cosine kernel on the original representation.
        self.key = nn.Linear(dim, size, bias=False)
        self.value = nn.Linear(dim, size, bias=False)
        self.route = nn.ModuleDict()
        self.output = nn.ModuleDict()
        self.log_scale = nn.ParameterDict()
        for i in depths:
            layer = str(i)
            self.route[layer] = nn.Linear(dim, size, bias=False)
            self.output[layer] = nn.Linear(size, dim, bias=False)
            self.log_scale[layer] = nn.Parameter(torch.linspace(6, 48, heads).log())
            nn.init.zeros_(self.route[layer].weight)
            # Identity at initialization, even for very aggressive compression.
            nn.init.zeros_(self.output[layer].weight)

    def _heads(self, x: Tensor) -> Tensor:
        return x.view(*x.shape[:2], self.heads, self.width).transpose(1, 2)

    def forward(
        self,
        predictor: ICLearning,
        support: Tensor,
        keys: Tensor,
        query: Tensor,
        ids: Tensor,
        subtract_active: bool = True,
    ) -> Tensor:
        """Retrieve using the current active states; never propagate labels from queries.

        Each selected support stays in the same class vocabulary. `subtract_active`
        removes the evidence available from the selected rows themselves, using
        the same query, key geometry and value projection for both reads.
        """
        if self.config["depths"][-1] >= len(predictor.tf_icl.blocks):
            raise ValueError("A retrieval depth exceeds the number of ICL blocks")
        k, dim = ids.size(1), keys.size(-1)
        origin = self.key(F.layer_norm(keys, (dim,)))
        query_base = self.key(F.layer_norm(query, (dim,)))
        base = self._heads(torch.cat((_gather(origin, ids), query_base), dim=1))
        values = self.value(F.layer_norm(support, (dim,)))
        full_key, full_value = F.normalize(self._heads(origin), dim=-1), self._heads(values)
        if subtract_active:
            sub_key = F.normalize(base[:, :, :k], dim=-1)
            sub_value = self._heads(_gather(values, ids))
        h = torch.cat((_gather(support, ids), query), dim=1)
        for i, block in enumerate(predictor.tf_icl.blocks):
            layer = str(i)
            if layer in self.route:
                direction = self._heads(self.route[layer](F.layer_norm(h, (dim,))))
                scale = self.log_scale[layer].clamp(max=4.6).exp()[None, :, None, None]
                q = F.normalize(base + direction, dim=-1) * scale.to(base.dtype)
                evidence = F.scaled_dot_product_attention(q, full_key, full_value, scale=1.0)
                if subtract_active:
                    evidence = evidence - F.scaled_dot_product_attention(q, sub_key, sub_value, scale=1.0)
                residual = self.output[layer](evidence.transpose(1, 2).flatten(2))
                h = h + residual
            h = block(h, train_size=k)
        q = h[:, k:]
        return predictor.decoder(predictor.ln(q) if predictor.norm_first else q).float()
