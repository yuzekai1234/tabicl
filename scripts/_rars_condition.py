"""Label and score moment interventions in the space of support positions.

    bash scripts/run_rars_functional.sh qcondition condition first
    bash scripts/run_rars_unified.sh rcondition1 4 4 1 study_rars_reg_functional.py --mode condition --tag rcondition1

Only diagnostics touch the support label coordinates. The prediction-moment
filter can also be obtained from filter_shift without any support outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


# ---- A small SVD for the known moments. Do not invert the near-constant class direction.
KINDS = ("label", "score")
MODES = ("hold_plus", "hold_minus", "free_plus", "free_minus", "projection", "detail")
ARMS = ("old", "query", "filter", *(name+"_"+mode for name in KINDS for mode in MODES))
STATS = ("rows", "rank", "energy", "explained", "paired", "free", "motion", "hold_error",
         "gram_error", "distance_error", "free_error", "actual", "query_change")


@dataclass
class _Space:
    """A thin matrix of left singular vectors and the corresponding affine map."""

    mean: Tensor
    left: Tensor
    inverse: Tensor

    def project(self, values: Tensor, x: Tensor | None = None) -> Tensor:
        """Least-squares prediction for the same rows or for a new block."""
        offset = values.mean(0)
        if self.left.size(1) == 0:
            return offset.expand(len(values) if x is None else len(x), -1)
        factors = self.left if x is None else (x.double()-self.mean) @ self.inverse
        return offset + factors @ (self.left.T @ (values-offset))


def _space(x: Tensor) -> _Space:
    if x.ndim != 2 or not len(x):
        raise ValueError("Empty moment anchor")
    data = x.double()
    mean = data.mean(0)
    centered = data-mean
    if not x.size(1) or len(x) < 2:
        return _Space(mean, data[:, :0], data.new_empty((x.size(1), 0)))
    u, s, vh = torch.linalg.svd(centered, full_matrices=False)
    # Discard the spurious sum-to-one noise of a rounded categorical distribution.
    keep = s > (s[0]*1.e-6).clamp_min(1.e-11)
    return _Space(mean, u[:, keep], vh[keep].T/s[keep])


@torch.no_grad()
def filter_shift(delta: Tensor, order: Tensor, score: Tensor) -> Tensor:
    """Fit only on the current receiver half, using all support rows for queries."""
    k = len(order)
    if (delta.ndim != 2 or score.ndim != 2 or len(score) != len(delta) or not 1 < k < len(delta)
            or not torch.equal(order.sort().values, torch.arange(k, device=order.device))):
        raise ValueError("Incorrect fold or posterior layout")
    filtered = torch.empty_like(delta)
    for group in order.tensor_split(2):
        filtered[group] = _space(score[group]).project(delta[group].double()).to(delta)
    filtered[k:] = _space(score[:k]).project(delta[:k].double(), score[k:]).to(delta)
    return filtered


# ---- Use compact reflectors. All operations are linear in the number of rows at fixed width.
class _Rotation:
    """Rotate paired coordinates in the orthogonal complement of a fixed anchor space."""

    def __init__(self, d: Tensor, space: _Space, seed: int):
        n = len(d)
        self.start = space.left.size(1)+1
        self.end = self.start+2*((n-self.start)//2)
        if d.dtype != torch.float64 or self.start > n:
            raise ValueError("Invalid rank or precision")
        rng = torch.Generator(device=d.device).manual_seed(seed)
        self.order = torch.randperm(n, generator=rng, device=d.device)
        self.back = self.order.argsort()
        basis = torch.cat((d.new_ones((n, 1)), space.left), 1)
        self.h, self.tau = torch.geqrf(basis[self.order])
        self.x = torch.ormqr(self.h, self.tau, d[self.order], transpose=True)
        self.block = self.x[self.start:self.end].reshape(-1, 2, d.size(1))
        self.energy = self.block.square().sum()
        sign = torch.randint(2, (len(self.block), 1), generator=rng, device=d.device)
        self.sign = (2*sign-1).to(d)

    def apply(self, common: Tensor, orientation: int) -> Tensor:
        """Return a signed rotation with squared movement twice the requested energy."""
        if orientation not in (1, -1):
            raise ValueError("Choose a rotation sign")
        cosine = (1.-common/self.energy.clamp_min(1.e-30)).clamp(0., 1.)
        sine = (1.-cosine.square()).clamp_min(0.).sqrt()*orientation*self.sign
        x = self.x.clone()
        a, b = self.block.unbind(1)
        pair = torch.stack((cosine*a-sine*b, sine*a+cosine*b), 1)
        x[self.start:self.end] = pair.flatten(0, 1)
        return torch.ormqr(self.h, self.tau, x)[self.back]


def _error(b: Tensor, difference: Tensor, radius: Tensor) -> Tensor:
    return (b.T @ difference).norm() / (radius*b.norm()).clamp_min(1.e-20)


def _diagnostic(d: Tensor, b: Tensor, seed: int) -> tuple[dict[str, Tensor], Tensor]:
    dtype = d.dtype
    x, b = d.double(), b.double()
    f = _space(b)
    restricted = _Rotation(x, f, seed)
    free = _Rotation(x, _space(b[:, :0]), seed)
    energy = torch.minimum(restricted.energy, free.energy)
    out = {}
    for tag, operator in (("hold", restricted), ("free", free)):
        for name, orientation in (("plus", 1), ("minus", -1)):
            out[tag+"_"+name] = operator.apply(energy, orientation).to(dtype).double()
    projected = f.project(x)
    out["projection"] = projected
    out["detail"] = x-projected+x.mean(0)

    # Check the precision actually sent to the frozen state, not just its FP64 construction.
    total = x.square().sum().clamp_min(1.e-20)
    offset = x.mean(0)
    energy0 = (x-offset).square().sum().clamp_min(1.e-20)
    rng = torch.Generator(device=d.device).manual_seed(911)
    probes = torch.randn((d.size(1), 4), device=d.device, dtype=torch.float64, generator=rng)
    gram = x.T @ (x @ probes)
    b1 = torch.cat((b.new_ones((len(b), 1)), b), 1)
    errors, movement, control, grams, deviations = [], [], [], [], []
    for key in ("hold_plus", "hold_minus", "free_plus", "free_minus"):
        z = out[key]
        move = (z-x).square().sum()
        movement.append(move/total)
        deviations.append((move-2.*energy).abs()/total)
        grams.append((z.T @ (z @ probes)-gram).norm()/(total*probes.norm()).clamp_min(1.e-20))
        if key.startswith("hold"):
            errors.append(_error(b1, z-x, total.sqrt()))
        else:
            errors.append(_error(b1[:, :1], z-x, total.sqrt()))
            control.append(_error(b, z-x, total.sqrt()))
    rows = torch.stack((total.new_tensor(len(x)), total.new_tensor(f.left.size(1)), total,
                        (projected-offset).square().sum()/energy0, restricted.energy/total, free.energy/total,
                        2.*energy/total, torch.stack(errors).amax(), torch.stack(grams).amax(),
                        torch.stack(deviations).amax(), torch.stack(control).mean(), torch.stack(movement).mean()))
    return {key: value.to(dtype) for key, value in out.items()}, rows


# ---- Full development panel. Only the score filter changes query shifts.
@torch.no_grad()
def candidates(
    delta: Tensor, order: Tensor, labels: Tensor, score: Tensor, record: list[Tensor],
) -> list[tuple[str, Tensor]]:
    """Produce the two equal-energy experiments and the affine projection controls."""
    k = len(order)
    if (len(labels) != k or labels.ndim != 2 or labels.size(1) != score.size(1)
            or any(t.device != delta.device for t in (order, score, labels))):
        raise ValueError("Expected fixed support coordinates and the same evidence space")
    result = {key: delta.clone() for key in ARMS}
    result["query"][:k].zero_()
    result["filter"] = filter_shift(delta, order, score)
    rows = []
    for fold, group in enumerate(order.tensor_split(2)):
        experiments = []
        for name, b in zip(KINDS, (labels, score), strict=True):
            interventions, stats = _diagnostic(delta[group], b[group], 17051+fold)
            for mode, value in interventions.items():
                result[name+"_"+mode][group] = value
            experiments.append(stats)
        rows.append(torch.stack(experiments))
    data = torch.stack(rows)
    scale = delta[k:].double().square().sum().clamp_min(1.e-20)
    qchange = (result["filter"][k:]-delta[k:]).double().square().sum()/scale
    data = torch.cat((data, qchange.expand(2, 2, 1)), dim=-1).cpu()
    if (data.shape != (2, 2, len(STATS)) or not torch.isfinite(data).all() or data[:, :, 7:10].max() > 5.e-6
            or not torch.equal(result["filter"][:k], result["score_projection"][:k])):
        raise ValueError(("Unbalanced rotation or unstable scoring map", data))
    record.append(data)
    return list(result.items())
