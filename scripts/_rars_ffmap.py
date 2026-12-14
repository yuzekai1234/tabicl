"""Does the first frozen feedforward transform select useful evidence directions?

Use via study_rars_functional.py and study_rars_reg_functional.py on A800
development inputs. Nothing is fitted to a query feature or a query label.
Both tasks use the exact same code. This is a mechanism study, not a
change to the locked method or to the frozen model.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import pi, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP, update
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Exact local Jacobian products using the FFN input and the unlabeled real row
def _center(t: Tensor) -> Tensor:
    return t - t.mean(1, keepdim=True)


class Response:
    """Row-local FFN feature and its two linear actions, omitting self-attention."""

    def __init__(self, layer: nn.Module, x: Tensor) -> None:
        if layer.training or not layer.norm_first or layer.activation_relu_or_gelu != 2:
            raise ValueError("Expected eval-mode pre-normalized GELU block")
        h = _center(x)
        self.scale = (h.square().mean(1, keepdim=True)+layer.norm2.eps).rsqrt()
        self.unit = h*self.scale
        self.input = layer.linear1.weight.float() * layer.norm2.weight.float()[None]
        self.output = layer.linear2.weight.float()
        g = layer.linear1(layer.norm2(x))
        self.gate = .5*(1.+torch.erf(g/sqrt(2.))) + g*torch.exp(-.5*g.square())/sqrt(2.*pi)
        self.hidden = layer.linear2(F.gelu(g))

    def _jac_norm(self, x: Tensor, idx: Tensor | slice) -> Tensor:
        v = self.unit[idx]
        return (_center(x) - v*(x*v).mean(1, keepdim=True))*self.scale[idx]

    def apply(self, v: Tensor, index: Tensor | slice = slice(None)) -> Tensor:
        """Evaluate J v where J is the derivative of the FFN increment."""
        a = F.linear(self._jac_norm(v, index), self.input)
        return F.linear(a * self.gate[index], self.output)

    def adjoint(self, v: Tensor, index: Tensor | slice = slice(None)) -> Tensor:
        """Evaluate Jᵀ v with exactly the same gates and normalization."""
        a = F.linear(v, self.output.T)
        return self._jac_norm(F.linear(a * self.gate[index], self.input.T), index)


def _match(target: Tensor, part: Tensor, n: int) -> Tensor:
    # Q receives its factor from A. No tuning or normalization over the query distribution.
    return part * (target[:n].norm() / part[:n].norm().clamp_min(1.e-9))


def _metric(ff: Response, d: Tensor, order: Tensor) -> Iterator[tuple[str, Tensor]]:
    def match(value: Tensor) -> Tensor:
        out = torch.empty_like(d)
        k = len(order)
        for group in order.tensor_split(2):
            out[group] = _match(d[group], value[group], len(group))
        out[k:] = _match(d, value, k)[k:]
        return out

    visible = ff.apply(d)
    sensitivity = ff.adjoint(visible)
    modes = {"jac": visible, "adj": ff.adjoint(d), "metric": sensitivity}
    for name, addition in modes.items():
        u = match(addition)
        for sign, w in (("plus", .5), ("minus", -.5)):
            yield name+"_"+sign, match(d+w*u)


# ---- Calibrate the evidence remaining after an FFN response, on receiver folds only
def _nonlinear(
    ff: Response, h: Tensor, field: EvidenceField, lam: float, residual: bool,
) -> Iterator[tuple[str, Tensor]]:
    t, k = field.scores.float(), len(field.order)
    a = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
    state = ff.hidden+h if residual else ff.hidden
    b = state[:k].norm().clamp_min(1.e-6)/sqrt(k)
    x, y = h/a, state/b
    w = walsh(t.size(1), h.size(1), t.device, SEED)
    result = {}
    # For the Q map, also render A temporarily to calibrate the amplitudes.
    for part in [*field.order.tensor_split(2), None]:
        idx = slice(None) if part is None else part
        n = k if part is None else len(part)
        ref = slice(k) if part is None else part
        def put(key: str, value: Tensor) -> None:
            if key not in result:
                result[key] = torch.empty_like(h)
            if part is None:
                result[key][k:] = value[k:]
            else:
                result[key][part] = value

        u, v, z = [m[idx] - m[ref].mean(0) for m in (x, y, t)]
        p, g = _ridge(u[:n], z[:n]), _ridge(v[:n], z[:n])
        innovation, new = z - u@p, z - v@g
        inverse = _inverse(p, w, lam)
        for name, value in (("residual", new), ("mix", (innovation+new)*.5)):
            put(name, value @ inverse)
        denom = p.T@p
        denom.diagonal().add_(lam)
        weights = torch.linalg.solve_ex(denom, new.T).result.T.contiguous()
        auxiliary = sqrt(lam) * (weights @ w)
        readout = weights @ g.T
        tangent = ff.adjoint(readout, idx)
        if residual:
            tangent = tangent + readout
        tangent = _match(weights@p.T, tangent*(a/b), n)
        put("pullback", tangent + auxiliary)
        ordinary = innovation @ inverse
        put("half", .5*(ordinary+tangent+auxiliary))
    for name, d in result.items():
        yield ("sum_" if residual else "ff_")+name, d*(field.confidence*STEP*a)


@torch.no_grad()
def candidates(
    model: nn.Module, hidden: Tensor, field: EvidenceField, lam: float, mode: str,
) -> Iterator[tuple[str, Tensor]]:
    """Compare derivative, residual and visibility controls against the original injection."""
    d = update(hidden, field, lam=lam)
    yield "old", d
    if mode == "gram":
        from _rars_gram_control import candidates as gram
        with torch.autocast(hidden.device.type, enabled=False):
            yield from gram(hidden, field, lam)
    elif mode == "graph_lift":
        from _rars_graph_lift import candidates as graph_lift

        with torch.autocast(hidden.device.type, enabled=False):
            yield from graph_lift(hidden, field, lam)
    elif mode == "variance":
        from _rars_operator_variance import candidates as variance

        with torch.autocast(hidden.device.type, enabled=False):
            yield from variance(hidden, field, lam)
    elif mode == "press":
        from _rars_press_gate import candidates as press

        with torch.autocast(hidden.device.type, enabled=False):
            yield from press(hidden, field, lam)
    elif mode == "phase":
        from _rars_pre_kernel import candidates as phase
        with torch.autocast(hidden.device.type, enabled=False):
            yield from phase(hidden, field, lam)
    elif mode == "response":
        with torch.autocast(hidden.device.type, enabled=False):
            h = hidden.float()
            ff = Response(model.tf_icl.blocks[0], h)
            yield from _metric(ff, d, field.order)
            yield from _nonlinear(ff, h, field, lam, False)
            yield from _nonlinear(ff, h, field, lam, True)
    else:
        raise ValueError(mode)
