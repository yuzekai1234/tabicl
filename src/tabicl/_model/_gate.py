"""Select a query-local correction from disjoint, support-only validation rows.

Hold back B rows from the deep support budget. The remaining K-B labeled rows
interact with each other. The B rows act as label-blind queries in the same
forward as real queries. No probe labels enter that forward. Each probe label
is used only to choose a task-specific mixture of local evidence terms, then
available as part of the full shallow feature memory for production queries.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ._evidence import Votes
from ._reader import ResidualReader
from ._selective import RowMemory, read_context, stratified_indices
from .inference_config import InferenceConfig
from .tabicl import TabICL


def split_budget(y: Tensor, k: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """Assign disjoint active support, validation and inactive rows within one table."""
    if not 1 <= k <= len(y):
        raise ValueError("Invalid deep budget")
    b = min(k // 8, 512, max(0, k - len(y.unique())))
    active = stratified_indices(y, k - b, seed)
    live = torch.ones(len(y), device=y.device, dtype=torch.bool)
    live[active] = False
    rest = torch.arange(len(y), device=y.device)[live]
    gen = torch.Generator(device=y.device).manual_seed(seed + 455)
    perm = torch.randperm(len(rest), generator=gen, device=y.device)
    return active, rest[perm[:b]], rest[perm[b:]]


def _directions(logits: Tensor, votes: Votes, temperature: float) -> Tensor:
    """Candidate logits are linear combinations of the same small set of directions."""
    ref = (logits / temperature).log_softmax(-1)
    return torch.cat((ref[:, None], votes.complete.log(), votes.active.log()), dim=1)


def _weights(logits: Tensor, votes: Votes, labels: Tensor, temperature: float) -> Tensor:
    """Average a fixed grid of candidates by predictive log loss on the probes.

    Use tempered likelihood and assign half the prior mass to the uncorrected
    model. If all corrections hurt performance the estimates shrink toward it.
    """
    n, scales, _ = votes.complete.shape
    if n != len(labels) or not n:
        raise ValueError("Calibration requires held-out support labels")
    device = logits.device
    ref, *terms = torch.eye(1 + 2 * scales, device=device).unbind()
    near, active = torch.stack(terms[:scales]), torch.stack(terms[scales:])
    strengths = torch.tensor([0.125, 0.25, 0.5, 0.75], device=device)[:, None, None]
    # Independent alternatives: interpolate, add a matched correction,
    # or increase local evidence while retaining a confident model prediction.
    pool = ref + strengths * (near - ref)
    delta = ref + strengths * (near - active)
    sharpen = ref + strengths * 0.5 * near
    extra = torch.cat((pool, delta, sharpen)).flatten(0, 1)
    candidates = torch.cat((ref[None], extra))
    features = _directions(logits, votes, temperature)
    z = torch.einsum("pm,bmc->pbc", candidates, features)
    logp = z.log_softmax(-1)[:, torch.arange(n, device=device), labels.long()].sum(1)
    score = 0.5 * logp
    score[0] += math.log(len(extra))
    return score.softmax(0) @ candidates


@torch.no_grad()
def gated_logits(
    model: TabICL,
    reader: ResidualReader | None,
    x: Tensor,
    y: Tensor,
    config: InferenceConfig,
    n_classes: int,
    k: int,
    seed: int,
    temperature: float,
) -> Tensor:
    """Read all labels through features while keeping the deep support budget at most K.

    With no reader, the heavy encoder processes just K support-derived rows
    (including probes) and the production queries. With a reader, all support
    rows use the heavy encoder but only K-B rows become deep context keys.
    """
    if not 0 < len(y) < len(x) or temperature <= 0:
        raise ValueError("Expected a support plus query table and positive temperature")
    active, probes, rest = split_budget(y.long(), k, seed)
    a, b, n = len(active), len(probes), len(y)
    train = torch.cat((active, rest)) if reader is not None else active
    inputs = torch.cat((x[train], x[probes], x[n:]))
    memory = RowMemory.encode(model, inputs, y[train], config, n_classes)
    ids = torch.arange(a, device=y.device)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        if reader is None:
            logits = read_context(model.icl_predictor, memory.support[None], memory.query[None], n_classes)[0]
        else:
            logits = reader(
                model.icl_predictor, memory.support[None], memory.keys[None], memory.query[None], ids[None],
                raw=inputs[None],
            )[0, :, :n_classes]
    if b == 0:
        return logits
    others = torch.cat((active, rest))
    heldout = Votes.read(torch.cat((x[others], x[probes])), y[others], ids, n_classes)
    weights = _weights(logits[:b], heldout, y[probes], temperature)
    production = Votes.read(x, y, active, n_classes)
    terms = _directions(logits[b:], production, temperature)
    return (weights @ terms) * temperature
