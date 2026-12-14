"""Factor the matched donor attention into group and conditional laws on A800.

Use only via study_rars_group_transport.py or study_rars_reg_group_transport.py.
Propagation intervenes on *all* heads and receivers. Only diagnostic summaries
use a subsample of receivers. No evaluation target is accepted by propagate.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from math import sqrt
from unittest.mock import patch

import torch
from torch import Tensor, nn

from tabicl._model import attention


CODES = tuple("".join(letters) for letters in product("01", repeat=3))
MODES = ("off", "old", "take", "block", *(p+c for p in "tr" for c in CODES))
ANCHORS = {"000": "off", "011": "take", "100": "block", "111": "old"}
DIAGNOSTICS = ("tv", "kl", "true_tv", "true_kl", "random_tv", "random_kl")
Pair = tuple[Tensor, Tensor]
Partition = tuple[Tensor, ...]


# ---- Index sets are fixed across layers, heads, receiver states and views
def partitions(y: Tensor, classification: bool, seed: int) -> tuple[dict[str, Partition], Tensor]:
    """Form nonempty groups and their exact size-matched permutation."""
    if y.ndim != 1 or not len(y) or not torch.isfinite(y).all():
        raise ValueError("Expected one nonempty finite support target")
    if classification:
        if not torch.equal(y, y.long()) or (y < 0).any():
            raise ValueError("Expected integer classes")
        level, assignment = torch.unique(y.long(), sorted=True, return_inverse=True)
    else:
        ranks = y.argsort(stable=True).argsort(stable=True)
        level, assignment = torch.unique((ranks*8)//len(y), sorted=True, return_inverse=True)
    generator = torch.Generator(device=y.device).manual_seed(int(seed)+721)
    perm = torch.randperm(len(y), generator=generator, device=y.device)
    actual = tuple(torch.where(assignment == i)[0] for i in range(len(level)))
    randomized = tuple(perm[index] for index in actual)
    return {"t": actual, "r": randomized}, level


def samples(n: int, device: torch.device) -> Tensor:
    """Use the same regular grid for every view of this sequence."""
    if n < 1:
        raise ValueError("Empty receiver block")
    return torch.linspace(0, n-1, min(64, n), device=device, dtype=torch.float64).round().long()


# ---- Memory-linear exact rearrangement of the softmax in each head
def partial(q: Tensor, k: Tensor, v: Tensor) -> Pair:
    """Return the conditional mean and natural log partition, trimmed to the query count."""
    if not (q.dtype == k.dtype == v.dtype == torch.float32 and k.shape == v.shape and k.size(-2)):
        raise ValueError("Expected nonempty fp32 groups")
    if q.device.type == "cuda":
        result = torch.ops.aten._scaled_dot_product_efficient_attention.default(q, k, v, None, True, 0., False)
        out, z = result[:2]
        return out, z[..., :q.size(-2)]
    scores = (q @ k.transpose(-1, -2))/sqrt(q.size(-1))
    return scores.softmax(-1) @ v, scores.logsumexp(-1)


def law(pair: Pair, groups: Partition) -> Tensor:
    """Calculate donor group mass without concatenating the within-group attention matrices."""
    q, k = pair
    values = []
    for idx in groups:
        local = k.index_select(2, idx)
        _, z = partial(q, local, local)
        values.append(z)
    return torch.stack(values, dim=-1).softmax(-1)


def route(pair: Pair, v: Tensor, mass: Tensor, groups: Partition) -> Tensor:
    """Take the specified group mass and a potentially different conditional Q/K pair."""
    q, k = pair
    if mass.shape != (*q.shape[:-1], len(groups)) or k.shape != v.shape:
        raise ValueError("Inconsistent group mass or value shape")
    result = torch.zeros_like(q, memory_format=torch.contiguous_format)
    for j, idx in enumerate(groups):
        u, _ = partial(q, k.index_select(2, idx), v.index_select(2, idx))
        result.addcmul_(u, mass[..., j:j+1])
    return result


# ---- Attention diagnostics are evaluated separately in double precision
def _distance(a: Tensor, b: Tensor) -> Tensor:
    tv = .5*(b-a).abs().sum(-1)
    kl = (b*(b.clamp_min(1.e-300).log()-a.clamp_min(1.e-300).log())).sum(-1)
    return torch.stack((tv.mean(), kl.mean()))


def diagnostic(
    pairs: list[Pair], membership: dict[str, Tensor], idx: Tensor, target: Tensor, classification: bool,
) -> Pair:
    """All keys, sampled receivers. Retain sufficient statistics for scoring after prediction."""
    weights = []
    for q, key in pairs:
        scores = q.index_select(2, idx).double() @ key.double().transpose(-1, -2)
        weights.append((scores/sqrt(q.size(-1))).softmax(-1)[0])
    distances = [_distance(*weights)]
    for name in "tr":
        selected = [w @ membership[name] for w in weights]
        distances.append(_distance(*selected))
        if name == "t" and classification:
            summary = torch.stack([p.mean(0) for p in selected])
    if not classification:
        estimates = [w @ target.double() for w in weights]
        summary = torch.stack([torch.stack((e.mean(0), e.square().mean(0)), dim=-1) for e in estimates])
    return torch.cat(distances), summary


def target_gain(values: Tensor, target: Tensor, level: Tensor, classification: bool) -> Tensor:
    """Change in true class mass or reduction in standardized mean head squared error."""
    if values.shape[-3:-1] != (2, len(target)):
        raise ValueError("Target not aligned to the sampled receivers")
    delta = values[..., 1, :, :] - values[..., 0, :, :]
    if classification:
        # A class with zero representatives has zero mass under both donors.
        return (delta*(target[:, None] == level)).sum(-1).mean(-1)
    return (2.*target.double()*delta[..., 0] - delta[..., 1]).mean(-1)


def _mask(group: Partition, k: int, device: torch.device) -> Tensor:
    membership = torch.zeros((k, len(group)), device=device, dtype=torch.float64)
    for j, idx in enumerate(group):
        membership[idx, j] = 1.
    if not torch.all(membership.sum(-1) == 1):
        raise ValueError("Not a partition of these support rows")
    return membership

# ---- Donors and receivers advance in lockstep, never keeping a history of keys
def _step(
    block: nn.Module, x: Tensor, k: int, rope: nn.Module | None, name: str, donors: dict[str, Pair],
    pairs: list[Pair], masses: dict[str, list[Tensor]], groups: dict[str, Partition],
) -> Tensor:
    native = attention.bounded_sdpa
    calls = []

    def redirect(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        if (mask is not None or drop != 0. or q.shape[0] != 1 or key.shape[2] != k or q.shape[2] != x.shape[1]
                or q.size(-1) != v.size(-1) or k != v.shape[2]):
            raise ValueError("Unexpected native attention")
        calls.append(True)
        if name in ("off", "old"):
            donors[name] = q, key
            pair = (q, key)
        elif name in ("take", "block"):
            pair = donors["old" if name == "take" else "off"]
        else:
            with torch.autocast(q.device.type, enabled=False):
                g, _, r, s = name
                out = route(pairs[int(s)], v.float(), masses[g][int(r)], groups[g])
            # Preserve the native sequence-major strides used by the output projection.
            return out.transpose(1, 2).contiguous().transpose(1, 2).to(v.dtype)
        return native(*pair, v, None, 0.)

    with patch.object(attention, "bounded_sdpa", redirect):
        q = block.norm1(x)
        kv = q[:, :k]
        y = x + block._attn_block(q, kv, kv, rope=rope)
    if len(calls) != 1:
        raise ValueError("Expected a single full attention call")
    return y + block._ff_block(block.norm2(y))


@torch.no_grad()
def propagate(
    pred: nn.Module, off: Tensor, on: Tensor, target: Tensor, seed: int, classification: bool,
    finish: Callable[[Tensor], Tensor],
) -> tuple[dict[str, Tensor], dict]:
    """Intervene in all heads and layers. Return only predictions and a small diagnostic trace."""
    layers = pred.tf_icl.blocks
    k, n = len(target), off.size(1)
    if (pred.training or len(layers) != 12 or not 0 < k < n or off.size(0) != 1
            or off.shape != on.shape or target.device != off.device):
        raise ValueError("Expected a single frozen twelve-layer context")
    states = {a: (on if a in ("old", "block") or a[0] in "tr" and a[1] == "1" else off) for a in MODES}
    groups, level = partitions(target, classification, seed)
    with torch.autocast(off.device.type, enabled=False):
        membership = {g: _mask(v, k, off.device) for g, v in groups.items()}
        idx = (samples(k, off.device), k + samples(n-k, off.device))
    traces, stats = [], [[], []]
    with attention.flash_attn3_toggle(False):
        for block in layers:
            if not block.norm_first:
                raise ValueError("Pre-norm layer required")
            donors, pairs, masses = {}, [], {}
            for name in states:
                if name == "t000":
                    with torch.autocast(off.device.type, enabled=False):
                        pairs = [(q.float(), key.float()) for q, key in (donors["off"], donors["old"])]
                        masses = {g: [law(pair, indices) for pair in pairs] for g, indices in groups.items()}
                        row = []
                        for i, sample in enumerate(idx):
                            readings, terms = diagnostic(pairs, membership, sample, target, classification)
                            row.append(readings)
                            stats[i].append(terms)
                        traces.append(torch.stack(row))
                states[name] = _step(block, states[name], k, pred.tf_icl.rope, name, donors, pairs, masses, groups)
            del donors, pairs, masses
        out = {a: finish(pred.decoder(pred.ln(h))) for a, h in states.items()}
    trace = torch.stack(traces)
    if not (torch.isfinite(trace).all() and all(torch.isfinite(x).all() for x in out.values())):
        raise ValueError("Nonfinite trajectory")
    if (trace[..., [1]]+1.e-9 < trace[..., [3, 5]]).any():
        raise ValueError("Violation of KL chain rule")
    record = dict(trace=trace, level=level, support=target_gain(torch.stack(stats[0]), target[idx[0]], level,
                                                            classification),
                  query=torch.stack(stats[1]), index=idx[1]-k, sizes=membership["t"].sum(0).long(),
                  errors=torch.stack([torch.stack([(out[g+c]-out[a]).double().abs().max()
                                                   for c, a in ANCHORS.items()]) for g in "tr"]))
    return out, record


def summarize(info: dict, y: Tensor, classification: bool) -> dict[str, Tensor]:
    """Called only after the final predictions have been produced."""
    change = target_gain(info["query"], y[info["index"]], info["level"], classification)
    result = dict(trace=info["trace"], errors=info["errors"], sizes=info["sizes"],
                  mass=torch.stack((info["support"], change), dim=1))
    if not all(v.isfinite().all() for v in result.values()):
        raise ValueError("Invalid trajectory summary")
    return {k: v.cpu() for k, v in result.items()}
