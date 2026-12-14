"""Single-kernel residuals for U and the frozen anchor context.

Run on A800 using
    bash scripts/run_rars_lab.sh krr1 12 kernel --source unit diag metric narrow

Explores Laplace KRR and one task-local average-gradient update (RFM).
No gradient of TabICL and no task names enter the source or write path.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass

import torch
from torch import Tensor

from _rars_lab import RUNS, View
from _rars_probe import _geom
from _selective_signal import _strength
from tabicl._model._anchor_posterior import Pullback


# ---- One positive definite field with a bounded set of basis functions
def dist(x: Tensor, z: Tensor) -> Tensor:
    """Euclidean distance in model coordinates."""
    return (x.square().sum(1, keepdim=True) + z.square().sum(1) - 2 * (x @ z.T)).clamp_min(0).sqrt()


def vectorize(x: Tensor, y: Tensor, c: int, anchors: Tensor, q: Tensor) -> tuple:
    """Form the complement fit and its single out-of-sample transform."""
    keep = torch.ones(len(y), dtype=torch.bool, device=x.device)
    keep[anchors] = False
    source, target = x[keep], torch.cat((x[anchors], q))
    center, scale = source.mean(0), source.std(0).clamp_min(.0001)
    a, b = [((s - center) / scale).clamp(-4, 4) / x.shape[1]**.5 for s in (source, target)]
    return a, torch.nn.functional.one_hot(y[keep], c).float(), b


@dataclass
class Field:
    """A Laplace expansion in one metric with a task-local offset."""

    basis: Tensor
    transform: Tensor
    coefficient: Tensor
    mean: Tensor

    def apply(self, x: Tensor) -> Tensor:
        """Evaluate a fixed function independently on every row."""
        q = self.map(x, self.transform)
        return torch.cat([(-dist(piece, self.basis)).exp() @ self.coefficient for piece in q.split(4096)]) + self.mean

    @staticmethod
    def map(x: Tensor, matrix: Tensor) -> Tensor:
        """Apply a full or diagonal metric."""
        return x @ matrix if matrix.ndim == 2 else x * matrix

    @classmethod
    def fit(cls, x: Tensor, y: Tensor, transform: Tensor, noise: float = .05, cap: int = 3072) -> Field:
        """Solve a regularized interpolant, using Nyström sufficient statistics for long tables."""
        u = cls.map(x, transform)
        mean = y.mean(0)
        n = len(u)
        if n <= cap:
            kernel = (-dist(u, u)).exp()
            kernel.fill_diagonal_(1. + noise)
            return cls(u, transform, torch.linalg.solve(kernel, y - mean), mean)
        generator = torch.Generator(device=x.device).manual_seed(411)
        center = u[torch.randperm(n, generator=generator, device=u.device)[:cap // 2]]
        gram = (-dist(center, center)).exp()
        gram.fill_diagonal_(1.)
        lhs = noise * gram.double()
        rhs = y.new_zeros((len(center), y.shape[1]), dtype=torch.float64)
        for start in range(0, n, 4096):
            k = (-dist(u[start:start+4096], center)).exp().double()
            lhs += k.T @ k
            rhs += k.T @ (y[start:start+4096] - mean).double()
        lhs.diagonal().add_(.001)
        return cls(center, transform, torch.linalg.solve(lhs, rhs).float(), mean)

    def agop(self, x: Tensor) -> Tensor:
        """Gradient Gram of the posterior function with respect to standardized coordinates."""
        generator = torch.Generator(device=x.device).manual_seed(49)
        sample = x[torch.randperm(len(x), generator=generator, device=x.device)[:512]]
        ref = self.map(sample, self.transform)
        d = dist(ref, self.basis)
        deriv = (-d).exp() / d.clamp_min(.0001)
        deriv[d < .001] = 0.
        cov = x.new_zeros((x.shape[1], x.shape[1]))
        for part in self.coefficient.T.split(8):
            coeff = deriv[None] * part[:, None, :]
            gradient = (coeff @ self.basis - coeff.sum(-1, keepdim=True) * ref).flatten(0, 1)
            jac = self.map(gradient, self.transform.T if self.transform.ndim == 2 else self.transform)
            cov += jac.T @ jac
        return cov


def axis(cov: Tensor, diagonal: bool, power: float) -> Tensor:
    """Change the input metric with a single normalized matrix power."""
    if diagonal or len(cov) > 512:
        vec = cov.diagonal()
        return (vec / vec.mean().clamp_min(1.e-8) + .01).pow(power)
    values, vectors = torch.linalg.eigh(cov)
    weight = (values.clamp_min(0) / values.mean().clamp_min(1.e-8) + .01).pow(power)
    return (vectors * weight) @ vectors.T


def fits(x: Tensor, y: Tensor, options: list[str]) -> dict:
    """Ablate the kernel apart from all choices about information transfer."""
    unit = torch.ones(x.shape[1], device=x.device)
    base = Field.fit(x, y, unit)
    cov = base.agop(x)
    result = {}
    for name in options:
        if name == "unit":
            predictor = base
        elif name == "narrow":
            predictor = Field.fit(x, y, unit * 3.)
        elif name == "smooth":
            predictor = Field.fit(x, y, unit * .3, .01)
        else:
            predictor = Field.fit(x, y, axis(cov, name.startswith("diag"), .5 if "half" in name else .25))
            if name.endswith("2"):
                predictor = Field.fit(x, y, axis(predictor.agop(x), name.startswith("diag"), .25))
        result[name] = predictor
    return result


# ---- Compare multiple ways to deliver exactly the same message
def screen(vs: list[View], raw: Tensor, scores: Tensor) -> dict:
    """Matched shallow-only, late and pre-ICL input controls for a single KRR estimator."""
    k = vs[0].k
    prob = scores.clamp_min(0.) + .02 / scores.shape[1]
    prob = prob / prob.sum(1, keepdim=True)
    z = prob.log()
    outputs = Counter()
    outputs["alone"] = z[k:]
    outputs["late"] = .5 * (raw + outputs["alone"])
    outputs["late2"] = .5 * raw + 2. * scores[k:]
    for v in vs:
        h = v.h[0].float()
        for name, t in (("projection", prob), ("raw", scores)):
            pull = Pullback.fit(h[:k], t[:k])
            msg = pull.message(h, t)[None]
            gain = _strength(z[:k]).sqrt()
            for tag, scale in (("sqrt", gain), ("one", 1.)):
                outputs[name + tag] += v.forward(scale * msg)[:, v.mapping]
        for method, delta in _geom(h, z, k).items():
            if method in ("prob_align", "prob_add", "prob_wide", "legacy"):
                outputs[method] += v.forward(delta[None])[:, v.mapping]
    return outputs


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Fit all requested kernels without accessing development labels."""
    x, y, q = vectorize(data["x"], data["labels"], data["meta"]["c"], data["ids"], data["query"])
    output, archive = {}, {}
    for name, fit in fits(x, y, args.source).items():
        state = fit.apply(q)
        archive[name] = state
        arms = screen(vs, raw, state)
        output.update({name + "/" + key: pred for key, pred in arms.items()})
    torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]), RUNS / args.name / f"{idx}.pt")
    return output
