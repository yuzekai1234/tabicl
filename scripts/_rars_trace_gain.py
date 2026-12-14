"""Single-pass attention controls in two RARS internal panels.

    bash scripts/run_rars_functional.sh qscale transfer first
    bash scripts/run_rars_unified.sh rscale01 4 4 1 study_rars_reg_functional.py --mode transfer --tag rscale01

Each intervention reads its own current support Q and K only. No receiver
uses another forward state to estimate the matching coefficient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from unittest.mock import patch

import torch
from torch import Tensor, nn

from _rars_pre_kernel import shuffle
from _rars_similarity import widened
from tabicl._model import attention

# ---- All low-rank controls use the same kernel, including both amplitude-zero controls
RANK = 8
OPTIONS = ("zero", "trace", "reverse", "labels", "scramble", "front", "end", "project")
ARMS = ("off", "old") + tuple(prefix + "_" + mode for prefix in ("plain", "joint") for mode in OPTIONS)


def _center(x: Tensor) -> Tensor:
    return x - x.mean(-2, keepdim=True)


@dataclass(frozen=True)
class Design:
    """Support-fitted geometry in unnormalized input units."""

    z: Tensor
    permuted: Tensor
    denominator: Tensor
    label_energy: Tensor
    ridge_scale: Tensor
    count: int

    @classmethod
    def from_rows(cls, x: Tensor, active: Tensor, delta: Tensor, order: Tensor) -> Design:
        """Use support-side centers and eigenvectors for every row."""
        n = len(order)
        if (not 2 <= n < len(x) or x.ndim != 2 or active.shape != x.shape or x.shape != delta.shape
                or x.size(1) < RANK or order.ndim != 1):
            raise ValueError("Mismatched row order or shape")
        d = delta.float()
        z = d - d[:n].mean(0)
        s = z[:n].T @ z[:n]
        _, directions = torch.linalg.eigh(.5*(s+s.T).double())
        z = z @ directions[:, -RANK:].float()
        support = z[:n]
        g = support.T @ support
        native = _center(x[:n].float()).square().sum()
        occupied = s.trace()
        denom = (native + occupied).clamp_min(1.e-12)
        labeled = (_center(active[:n].float()).square().sum() + occupied).clamp_min(1.e-12)
        ridge = g.trace() / (denom * g.square().sum().clamp_min(1.e-24))
        return cls(z, shuffle(z, order), denom, labeled, ridge, n)

    def slope(self, q: Tensor, k: Tensor, method: str) -> Tensor:
        """Signed mean self-match contrast per input energy, or a shrunk projection."""
        if q.size(-2) < self.count or k.size(-2) != self.count or q.shape[:-2] != k.shape[:-2]:
            raise ValueError("Require all support queries and exactly all support keys")
        a, b = _center(q[..., :self.count, :].float()), _center(k.float())
        if method == "project":
            t = self.z[:self.count].T
            return ((t @ a)*(t @ b)).sum((-1, -2), keepdim=True) * self.ridge_scale
        dot = (a * b).sum((-1, -2), keepdim=True)
        return dot / (self.label_energy if method == "labels" else self.denominator)

    def factors(self, q: Tensor, k: Tensor, mode: str, block: int) -> tuple[Tensor, Tensor]:
        """Give the factor pair for a signed rank-eight softmax perturbation."""
        if mode not in OPTIONS or not 0 <= block < 12:
            raise ValueError((mode, block))
        beta = self.slope(q, k, mode)
        if mode == "zero" or (mode == "front" and block >= 4) or (mode == "end" and block < 8):
            beta = torch.zeros_like(beta)
        elif mode == "reverse":
            beta = -beta
        z = self.permuted if mode == "scramble" else self.z
        root = beta.abs().sqrt()
        return root*z[:q.size(-2)], (root*beta.sign())*z[:self.count]


# ---- Single pass per arm, no donor states
@torch.no_grad()
def forward_one(
    pred: nn.Module, state: Tensor, geom: Design, finish: Callable[[Tensor], Tensor], variant: str,
) -> Tensor:
    """Run all frozen layers, changing only Q/K inner products."""
    enc = pred.tf_icl
    if len(enc.blocks) != 12 or state.shape[:2] != (1, len(geom.z)):
        raise ValueError("Wrong model or context")
    with attention.flash_attn3_toggle(False):
        for j, block in enumerate(enc.blocks):
            keys = block.norm1(state)
            ref = keys[:, :geom.count]
            if variant == "native":
                change = block._attn_block(keys, ref, ref, rope=enc.rope)
            else:
                calls = []

                def modify(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, dropout: float) -> Tensor:
                    if mask is not None or dropout != 0. or k.shape != v.shape or len(q) != 1:
                        raise ValueError("Unexpected attention call")
                    calls.append(True)
                    with torch.autocast(q.device.type, enabled=False):
                        return widened(q, k, v, *geom.factors(q, k, variant, j))

                with patch.object(attention, "bounded_sdpa", modify):
                    change = block._attn_block(keys, ref, ref, rope=enc.rope)
                if len(calls) != 1:
                    raise ValueError("Wrong number of attention calls")
            if not block.norm_first:
                raise ValueError("Expected pre-normalization")
            state = state + change
            state = state + block._ff_block(block.norm2(state))
        return finish(pred.decoder(pred.ln(state)))


def run(
    pred: nn.Module, off: Tensor, on: Tensor, raw: Tensor, d: Tensor, order: Tensor, finish: Callable[[Tensor], Tensor],
) -> dict[str, Tensor]:
    """Evaluate all development arms with an identical row geometry."""
    with torch.autocast(off.device.type, enabled=False):
        design = Design.from_rows(raw, off[0], d, order)
    outputs = {}
    for name in ARMS:
        base = on if name.startswith("joint_") or name == "old" else off
        mode = name.split("_")[1] if "_" in name else "native"
        outputs[name] = forward_one(pred, base, design, finish, mode)
    return outputs
