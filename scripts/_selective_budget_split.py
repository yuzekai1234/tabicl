"""Split a fixed local score correction between hidden and output space.

Use via study_selective_budget_split.py. For centered hidden state x, score z
and ridge readout W, let r be z minus the local prediction. Instead of adding
an unbounded second copy of the same source to a mixture, choose a fraction
at the input and return only the remaining linear correction at the output.
See docs/selective_method.md for the exact surrogate statement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from _selective_signal import _strength
from tabicl._model._anchor_posterior import RowMessage


# ---- One row-local update and its image under the current readout
@dataclass
class SplitScore:
    """Precompute only the corrections, with no separate neural evaluation."""

    delta: Tensor
    scores: Tensor
    predicted: Tensor
    sent: Tensor
    mix: float
    base: float

    @classmethod
    @torch.no_grad()
    def build(
        cls, h: Tensor, msg: RowMessage, *, mix: float = .25, base: float = .75, gate: bool = False,
    ) -> SplitScore:
        """Use d=(mix/base)rB, optionally attenuated by support probability variation."""
        if (not 0 < mix < 1 or not 0 < base <= 1 or msg.fold_order is None
                or not 2 <= msg.active < len(msg.scores)):
            raise ValueError("Need active and query rows and nonzero mix and base coefficients")
        k, z = msg.active, msg.scores
        local = replace(msg, gain=mix / base, projection=None)
        d = local(h)
        linear = local.projection
        with torch.autocast(h.device.type, enabled=False):
            if gate:
                for ids in msg.fold_order.tensor_split(2):
                    d[0, ids] *= _strength(z[ids]).sqrt()
                d[0, k:] *= _strength(z[:k]).sqrt()
            pred = linear.offset + (h[0, k:].float() - linear.center) @ linear.read
            sent = d[0, k:] @ linear.read
        return cls(d, z[k:], pred, sent, mix, base)

    def output(self, logits: Tensor, subtract: bool = True, residual_only: bool = False) -> Tensor:
        """Combine a single updated deep answer, including its prior correction."""
        if logits.shape != self.scores.shape:
            raise ValueError("Independent query logits must have the same shape as the memory scores")
        z = self.scores - self.predicted if residual_only else self.scores
        return self.base * (logits - self.sent if subtract else logits) + self.mix * z

    def diagnostics(self, delta_logits: Tensor) -> dict:
        """Describe how well the projected displacement resembles a measured change.

        Only this offline diagnostic consumes a second counterfactual logit.
        """
        sent, change = (t - t.mean(1, keepdim=True) for t in (self.sent, delta_logits))
        alignment = (sent * change).sum() / (sent.norm() * change.norm()).clamp_min(1.e-12)
        innovation = self.scores - self.predicted
        energy = (self.mix * innovation).norm().clamp_min(1.e-12)
        left = (self.mix * innovation - self.base * sent).norm() / energy
        return dict(alignment=float(alignment), remainder=float(left),
                    scale=float(change.norm() / sent.norm().clamp_min(1.e-12)))
