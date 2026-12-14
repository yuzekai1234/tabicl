"""Frozen official path probes on A800. No scores are fed back into any predictor.

Used by study_rars_class_paths.py, study_rars_reg_paths.py and
report_rars_formal_paths.py. Match real SDPA inputs in every native head.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor, nn

from _rars_routes import CLAMPS, DIRECT, MEASURES, intervene, sample


# ---- Both tasks see the same direct factorial and four transplants
PATHS = DIRECT + CLAMPS
FIELDS = (*MEASURES[:-2], "mass", "base_mass")
ROLES = ("support", "query")
LINKS = ("on", "take_a", "block_a", "a", "v", "r")
PREDICTORS = ("tv", "cosine", "target")


@torch.no_grad()
def paths(
    model: nn.Module,
    active: Tensor,
    hidden: Tensor,
    delta: Tensor,
    moments: Tensor,
    finish: Callable[[Tensor], Tensor],
    amp: bool,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Run real 12-layer interventions with natural endpoints in the same computation."""
    k = len(moments)
    if hidden.shape != delta.shape or active.shape != hidden[:, :k].shape or len(hidden) != 1:
        raise ValueError("Expected a single ordered sequence")
    with torch.autocast(hidden.device.type, enabled=amp):
        query = hidden[:, k:]
        off = torch.cat((active, query), dim=1)
        on = torch.cat(((active.float()+delta[:, :k]).to(active.dtype),
                        (query.float()+delta[:, k:]).to(query.dtype)), dim=1)
        out, probe = intervene(model, off, on, k, moments, finish, arms=PATHS)
    if tuple(out) != PATHS or set(probe) != {"ids", *FIELDS}:
        raise ValueError("Missing trajectories or diagnostic inputs")
    return out, probe


def pool(records: list[dict[str, Tensor]]) -> dict[str, np.ndarray]:
    """Average across native views without adapting the positions."""
    if not records or not all(torch.equal(records[0]["ids"], r["ids"]) for r in records):
        raise ValueError("Inconsistent attention samples across views")
    fields = {k: torch.stack([r[k] for r in records]).mean(0).cpu().numpy() for k in FIELDS}
    return dict(ids=records[0]["ids"].cpu().numpy(), **fields)


# ---- Target-dependent diagnostics. Only call after the natural and all mixed outputs are complete
def target_change(
    observation: dict[str, np.ndarray], y: np.ndarray, continuous: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return change and baseline on the same measurement scale as the development study."""
    change, base = observation["mass"], observation["base_mass"]
    if base.shape != change.shape or change.shape[:2] != (12, len(y)) or np.ndim(y) != 1:
        raise ValueError("Unexpected target moments")
    if continuous:
        if base.shape[-1] != 2:
            raise ValueError("Require exactly two regression moments")
        return 2.*y*change[..., 0]-change[..., 1], 2.*y*base[..., 0]-base[..., 1]-y**2
    if np.any((y < 0) | (y >= base.shape[-1])) or y.dtype.kind not in ("i", "u"):
        raise ValueError("Target absent from the training vocabulary")
    rows = np.arange(len(y))
    return change[:, rows, y], base[:, rows, y]


def describe(
    k: int,
    q: int,
    observation: dict[str, np.ndarray],
    sampled_y: np.ndarray,
    loss: np.ndarray,
    continuous: bool,
) -> dict:
    """Summarize full-key probability changes and sampled within-draw associations.

    Parameters
    ----------
    k, q : int
        Complete counts, before selecting positions for diagnostic measurements.
    observation : dict
        Native projections summarized on the fixed midpoint sample.
    sampled_y : np.ndarray
        Original joint class or standardized real label, including sampled support rows.
    loss : np.ndarray
        Per-path NLL or squared error for the sampled queries only. Row zero is no write.
    continuous : bool
        Interpret the last axis of the observed moments as (z, z squared).
    """
    ids = observation["ids"]
    if not np.array_equal(ids, sample(k, k+q, torch.device("cpu")).numpy()):
        raise ValueError("Label-dependent or incomplete sample")
    sel = ids >= k
    if loss.shape != (len(PATHS), sel.sum()) or not np.isfinite(loss).all():
        raise ValueError("Missing per-query predictions")
    target, initial = target_change(observation, sampled_y, continuous)
    fields = dict(observation, target=target, initial=initial)
    x = np.stack([fields[t] for t in MEASURES], axis=-1).astype(np.float64)
    if x.shape != (12, len(ids), len(MEASURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid or incomplete measurements")
    layers = np.stack([x[:, mask].mean(1) for mask in (~sel, sel)])
    features = x[:, sel].mean(0)[:, [MEASURES.index(t) for t in PREDICTORS]]
    change = (loss[0]-loss[[PATHS.index(t) for t in LINKS]]).T
    ranks = rankdata(np.column_stack([features, change]), axis=0)
    ranks -= ranks.mean(0)
    denom = np.linalg.norm(ranks, axis=0)
    ranks /= np.where(denom == 0., 1., denom)
    r = len(PREDICTORS)
    rho = ranks[:, :r].T @ ranks[:, r:]
    associations = {}
    for j, name in enumerate(LINKS):
        for i, feature in enumerate(PREDICTORS):
            valid = sel.sum() >= 3 and denom[i] > 0 and denom[r+j] > 0
            associations[name+"_"+feature] = float(rho[i, j]) if valid else None
    return dict(layers=layers.tolist(), association=associations,
                positions=ids.tolist(), queries=int(sel.sum()), keys=k)
