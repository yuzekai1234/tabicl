"""Continuous-column contrasts from support-only class moments.

See scripts/study_selective_class_moments.py. Inspired by regularized discriminant
analysis (Friedman, 1989). Use fixed prior counts, no target-task hyperparameter
search. Form no pairwise matrix over support rows. A separate calibration on
the visible K labels chooses the weights of these score channels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_exact import KeyMemory


# ---- Global sufficient statistics
@dataclass
class ClassMoments:
    """Linear and quadratic contrasts in units learned exclusively from U."""

    center: Tensor
    scale: Tensor
    means: Tensor
    factor: Tensor
    logdet: Tensor
    linear: Tensor
    adjust: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int) -> ClassMoments:
        """Pool second moments toward the shared within-class covariance."""
        if (x.ndim != 2 or len(x) < 2 or x.size(1) < 1 or y.shape != (len(x),) or classes < 2
                or not torch.isfinite(x).all()):
            raise ValueError("Expected finite observations with matching class labels")
        n, d = x.shape
        with torch.autocast(x.device.type, enabled=False):
            raw = x.double()
            center = raw.mean(0)
            scale = (raw - center).square().mean(0).sqrt().clamp_min(1.e-8)
            z = (raw - center) / scale
            hot = F.one_hot(y.long(), classes).double()
            mass = hot.sum(0)
            means = (hot.T @ z) / (mass + 1.)[:, None]
            # Include one zero-mean pseudo-observation to stabilize rare classes.
            blocks = []
            for j in range(classes):
                weight = hot[:, j:j + 1]
                blocks.append(z.T @ (z * weight) - (mass[j] + 1.) * means[j, :, None] * means[j, None, :])
            within = torch.stack(blocks)
            shared = within.sum(0) / n
            strength = d + 1.
            partial = (within + strength * shared) / (mass + strength)[:, None, None]
            identity = torch.eye(d, device=x.device, dtype=torch.float64)
            # The weak floor protects exact dependencies and the stronger
            # ridge suppresses small directions in poorly estimated systems.
            ridge = z.new_tensor([1.e-6, min(.5, d / n)])[:, None, None]
            shared = .5 * (shared.T + shared)
            partial = .5 * (partial + partial.transpose(1, 2))
            base = shared[None] + ridge * identity
            cov = partial[None] + ridge[:, None] * identity
            linear = torch.linalg.solve_ex(base, means.T.expand(2, -1, -1)).result
            adjust = .5 * (linear.transpose(1, 2) * means).sum(2)
            chol = torch.linalg.cholesky_ex(cov)
            if int(chol.info.max()):
                raise ValueError("Unstable regularized covariance")
            logdet = 2. * chol.L.diagonal(dim1=-2, dim2=-1).log().sum(2)
            # Store the triangular whitening maps so that prediction requires
            # only matrix multiplies and squared norms, without subtracting
            # two large and nearly equal quadratic forms.
            transform = torch.linalg.solve_triangular(chol.L, identity.expand_as(chol.L), upper=False)
            return cls(center, scale, means, transform, logdet, linear, adjust)

    @torch.no_grad()
    def raw(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Two regularization values × rows × classes, before monotone compression."""
        with torch.autocast(x.device.type, enabled=False):
            z = (x.double() - self.center) / self.scale
            linear = z @ self.linear - self.adjust[:, None, :]
            pieces = []
            for j in range(len(self.means)):
                t = (z - self.means[j]) @ self.factor[:, j].transpose(1, 2)
                pieces.append(-.5 * (t.square().sum(2) + self.logdet[:, j:j + 1]))
            return linear, torch.stack(pieces, dim=2)

    @torch.no_grad()
    def read(self, x: Tensor) -> Tensor:
        """Use only relative class scores, centering separately for every row."""
        if x.ndim != 2 or not len(x) or x.size(1) != len(self.center):
            raise ValueError("Wrong query shape")
        output = []
        for block in x.split(16384):
            lin, quad = self.raw(block)
            value = torch.cat([lin, quad], 0)
            limited = (value - value.mean(2, keepdim=True)).asinh()
            output.append((limited - limited.mean(2, keepdim=True)).permute(1, 2, 0).float())
        return torch.cat(output, dim=0)

    def tensors(self) -> list[Tensor]:
        """Return retained tensor storage for accounting."""
        return list(vars(self).values())


@dataclass
class GlobalEvidence:
    """Four class moment scores followed by optional exact conditional keys."""

    moments: ClassMoments
    prior: Tensor
    exact: KeyMemory | None = None

    @property
    def width(self) -> int:
        """Number of extra calibrated terms."""
        return 4 + (self.exact.width if self.exact is not None else 0)

    def read(self, x: Tensor) -> Tensor:
        """Query all selected channels without exposing any external examples."""
        moments = self.moments.read(x)
        return moments if self.exact is None else torch.cat((moments, self.exact.read(x)), dim=2)

    def tensors(self) -> list[Tensor]:
        """Include exact keys when present."""
        return self.moments.tensors() + [self.prior] + (self.exact.tensors() if self.exact else [])
