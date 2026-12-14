"""Test labeled attention keys with one padded SDPA in a single layer.

    bash scripts/run_rars_functional.sh qmid midpoint first
    bash scripts/run_rars_unified.sh rmid1 4 4 1 study_rars_reg_functional.py --tag rmid1 --mode midpoint

The development driver visits all interventions. For a single prediction call
forward on one state with the specified layer and action. Never append a key.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import patch

import torch
from torch import Tensor, nn

from _rars_mirror_attention import augmented
from tabicl._model import attention


# ---- Same padding for each arm in a pair. Match the shared original mirror controls.
PLANS = {
    "base_pad": (6, "pad"), "base_uniform": (6, "uniform"),
    "pad": (6, "pad"), "uniform": (6, "uniform"),
    "fitted": (6, "fitted"), "error": (6, "error"), "reverse": (6, "reverse"), "shuffled": (6, "shuffled"),
    "support": (6, "support"), "query": (6, "query"),
    "early_pad": (2, "pad"), "early": (2, "uniform"),
    "late_pad": (11, "pad"), "late": (11, "uniform"),
}
SAME = ("base_pad", "pad", "uniform", "early_pad", "late_pad")
FIELDS = ("layer", "heads", "rows", "keys", "head", "extra", "matrix")


def factors(labels: Tensor, target: Tensor, action: str) -> tuple[Tensor, Tensor]:
    """Return the receiver and support factors without constructing a query-by-key matrix."""
    k = len(labels)
    if (labels.ndim != 2 or target.ndim != 2 or labels.size(1) != target.size(1)
            or not 0 < k < len(target) or labels.size(1) < 1 or labels.device != target.device):
        raise ValueError("Incompatible receiver and key evidence")
    e = target-labels.mean(0)
    marker = labels
    if action == "fitted":
        marker = target[:k]
    elif action == "error":
        marker = labels-target[:k]
    elif action == "shuffled":
        gen = torch.Generator(device=labels.device).manual_seed(257)
        marker = labels[torch.randperm(k, generator=gen, device=labels.device)]
    elif action == "pad":
        e.zero_()
    elif action == "reverse":
        e.neg_()
    elif action == "support":
        e[k:] = 0.
    elif action == "query":
        e[:k] = 0.
    elif action != "uniform":
        raise ValueError("Unknown treatment")
    return e, marker


def bias(
    q: Tensor, key: Tensor, v: Tensor, labels: Tensor, target: Tensor, action: str,
) -> tuple[Tensor, tuple[int, ...]]:
    """Apply the original SDPA scale and charge the full extended QK and AV dimensions."""
    e, marker = factors(labels, target, action)
    h, n, d = q.shape[1:]
    k, m = marker.shape
    extra = 8*((m+7)//8)
    if n != len(e) or k != key.size(-2):
        raise ValueError("Every visible key must be a real labeled row")
    raw, _ = augmented(q, key, v, marker, e.expand(1, h, n, m))
    return raw, (h, n, k, d, extra, 4*h*n*k*extra)


# ---- Frozen network. Keep labels in the usual path and add only the factored bias in one block.
@torch.no_grad()
def forward(
    pred: nn.Module,
    state: Tensor,
    labels: Tensor,
    target: Tensor,
    layer: int,
    action: str,
) -> tuple[Tensor, tuple[int, ...] | None]:
    """Run one frozen state with a single bias, or layer zero to reproduce the natural trajectory."""
    k = len(labels)
    encoder = pred.tf_icl
    if (pred.training or len(encoder.blocks) != 12 or len(state) != 1 or not 0 < k < state.size(1)
            or len(target) != state.size(1) or not 0 <= layer <= len(encoder.blocks)
            or (layer == 0) != (action == "")):
        raise ValueError("Expected one frozen v2 context and one valid layer")
    calls = []

    def intervene(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        if mask is not None or drop != 0.:
            raise ValueError("Unexpected attention mask or dropout")
        with torch.autocast(q.device.type, enabled=False):
            value, cost = bias(q, key, v, labels, target, action)
        calls.append((layer, *cost))
        return value

    with attention.flash_attn3_toggle(False):
        for number, block in enumerate(encoder.blocks, start=1):
            if number == layer:
                with patch.object(attention, "bounded_sdpa", intervene):
                    state = block(q=state, train_size=k, rope=encoder.rope)
            else:
                state = block(q=state, train_size=k, rope=encoder.rope)
    if len(calls) != int(layer != 0):
        raise ValueError("Expected exactly one SDPA in every intervened block")
    return pred.decoder(pred.ln(state)), (calls[0] if calls else None)


def run(
    pred: nn.Module, off: Tensor, on: Tensor, labels: Tensor, target: Tensor, finish: Callable[[Tensor], Tensor],
) -> tuple[dict[str, Tensor], Tensor]:
    """Obtain the full factorial comparison with padding, shuffled keys and residual controls."""
    if off.shape != on.shape:
        raise ValueError("The paired states require the same real support and queries")
    for item in (labels, target):
        if not torch.isfinite(item).all() or item.float().norm(dim=1).amax() > 1.00001:
            raise ValueError("Expected unit-ball evidence")
    outputs, costs = {}, []
    for name in ("off", "old", *PLANS):
        s = off if name == "off" or name.startswith("base_") else on
        scores, receipt = forward(pred, s, labels, target, *PLANS.get(name, (0, "")))
        outputs[name] = finish(scores)
        if receipt is not None:
            costs.append(receipt)
    return outputs, torch.as_tensor(costs, dtype=torch.long)
