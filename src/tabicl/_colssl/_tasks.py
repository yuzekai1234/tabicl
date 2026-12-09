"""SSL tasks of the column encoder (docs/delevopment/col_ssl_tasks.csv): task specs, loss and metrics.

Targets follow the encoder's token layout: token 0 is Y, tokens 1..d the feature columns. A task is defined on
tokens (``col``) or unordered token pairs (``pair``). The part of a task that involves Y is its own CSV task (C4 on Y
is Y1, R1 with Y is C1, R2a with Y is C1b), so every CSV task is normalized by its own number of labelled samples and
the CSV tasks are summed with equal (or user-given) weights; otherwise the d^2 column pairs would drown the d
column-to-Y pairs.

Label values (``-1`` / NaN = no label):

- ``merge`` (C2): index into ``MERGE_TYPES``;
- ``conv`` (C4 / Y1): index into ``CONVERTERS``;
- ``hop`` (R1 / C1): ``0`` same SCM node, ``1 .. K-1`` that many hops, ``K`` = at least K hops, ``K + 1``
  disconnected (shortest undirected path on the column-level graph, latent vertices counted). Label files store
  raw distances; ``bin_hops`` maps them to these classes at load time;
- ``strength`` (R2a / C1b): share of the downstream column's variation driven by the other column, in [0, 1];
- ``func`` (R2b): index into ``FUNC_TYPES``;
- ``value`` (C5): single-column predictive value (L(∅) - L({i})) / L(∅), about [0, 1] (counting estimate on extra
  rows of the same SCM, ``scripts/gen_col_value_prior.py``; slightly negative values are estimation noise);
- ``synergy`` (R3): ([L({i}) - L({i,j})] - [L(∅) - L({j})]) / L(∅) in [-1, 1], > 0 complementary, < 0 redundant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from tabicl.prior.graph_lib._col_graph import CONVERTERS, FUNC_TYPES, HOP_DISCONNECTED, MERGE_TYPES


@dataclass(frozen=True)
class TaskSpec:
    """One SSL task.

    Parameters
    ----------
    key : str
        Key of the task in the label dicts and in the model's logits.

    level : str
        ``"col"`` (one target per token) or ``"pair"`` (one target per unordered token pair).

    kind : str
        ``"cls"`` (cross-entropy over ``n_out`` classes) or ``"reg"`` (target in [lo, hi], ``n_out = 1``).

    n_out : int
        Number of classes, or 1 for regression.

    feat_id : str or None
        CSV id of the part on feature columns / feature-column pairs (None: not trained).

    y_id : str or None
        CSV id of the part on Y / pairs with Y (None: not trained).

    lo, hi : float, default=0.0, 1.0
        Range of a regression target; the head predicts ``lo + sigmoid(logit) * (hi - lo)`` and the target is
        clipped to the range for the loss. Defaults keep checkpoints written before these fields loadable.
    """

    key: str
    level: str
    kind: str
    n_out: int
    feat_id: Optional[str]
    y_id: Optional[str]
    lo: float = 0.0
    hi: float = 1.0

    def to_unit(self, target: Tensor) -> Tensor:
        """Regression target mapped to [0, 1] (the BCE target)."""
        return ((target - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0)

    def from_logit(self, logit: Tensor) -> Tensor:
        """Regression prediction on the target scale."""
        return self.lo + logit.sigmoid() * (self.hi - self.lo)


def default_tasks(hop_k: int = 3, keys: Optional[List[str]] = None) -> List[TaskSpec]:
    """The task list of col_ssl_tasks.csv.

    Parameters
    ----------
    hop_k : int, default=3
        Hop distances of at least ``hop_k`` share one class (R1 / C1 have ``hop_k + 2`` classes).

    keys : list of str, optional
        Keep only these tasks (by ``TaskSpec.key``).
    """
    tasks = [
        TaskSpec("merge", "col", "cls", len(MERGE_TYPES), "C2", None),
        TaskSpec("conv", "col", "cls", len(CONVERTERS), "C4", "Y1"),
        TaskSpec("hop", "pair", "cls", hop_k + 2, "R1", "C1"),
        TaskSpec("strength", "pair", "reg", 1, "R2a", "C1b"),
        TaskSpec("func", "pair", "cls", len(FUNC_TYPES), "R2b", None),
        TaskSpec("value", "col", "reg", 1, "C5", None),
        TaskSpec("synergy", "pair", "reg", 1, "R3", None, lo=-1.0, hi=1.0),
    ]
    if keys is not None:
        unknown = set(keys) - {t.key for t in tasks}
        if unknown:
            raise ValueError(f"Unknown SSL tasks: {sorted(unknown)}")
        tasks = [t for t in tasks if t.key in keys]
    return tasks


def bin_hops(hop: Tensor, hop_k: int) -> Tensor:
    """Raw hop distances -> classes ``0 .. K-1``, ``K`` (at least K hops), ``K + 1`` (disconnected); -1 stays."""
    out = hop.clone()
    out[(hop >= hop_k) & (hop != HOP_DISCONNECTED)] = hop_k
    out[hop == HOP_DISCONNECTED] = hop_k + 1
    return out


def _task_parts(spec: TaskSpec, logits: Tensor, target: Tensor) -> Iterator[Tuple[str, Tensor, Tensor]]:
    """Yields ``(csv_id, logits, target)`` of the labelled samples of the feature part and of the Y part.

    Pairs are taken once (i < j); padded tokens carry no label and drop out with the unlabelled ones.
    """
    if spec.level == "col":
        parts = [(spec.feat_id, logits[:, 1:], target[:, 1:]), (spec.y_id, logits[:, 0], target[:, 0])]
    else:
        N = target.shape[1]
        iu = torch.triu_indices(N - 1, N - 1, offset=1, device=target.device) + 1
        parts = [
            (spec.feat_id, logits[:, iu[0], iu[1]], target[:, iu[0], iu[1]]),
            (spec.y_id, logits[:, 0, 1:], target[:, 0, 1:]),
        ]
    for csv_id, lg, tg in parts:
        if csv_id is None:
            continue
        lg, tg = lg.reshape(-1, lg.shape[-1]), tg.reshape(-1)
        valid = ~torch.isnan(tg) if spec.kind == "reg" else tg >= 0
        yield csv_id, lg[valid], tg[valid]


def ssl_loss(
    logits: Dict[str, Tensor],
    targets: Dict[str, Tensor],
    tasks: List[TaskSpec],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[Tensor, Dict[str, float]]:
    """Sum over CSV tasks of the per-task mean loss.

    Classification uses cross-entropy; regression uses binary cross-entropy with the target mapped to [0, 1]
    (``TaskSpec.to_unit``; a bounded regression loss with better gradients than MSE near the ends).

    Parameters
    ----------
    logits : dict of Tensor
        Model outputs per task key.

    targets : dict of Tensor
        Padded targets per task key (see ``tabicl._colssl._data.collate_labels``); missing keys skip the task.

    tasks : list of TaskSpec

    weights : dict, optional
        Weight per CSV id (default 1).

    Returns
    -------
    loss : Tensor

    stats : dict of float
        ``<csv_id>/loss``, ``<csv_id>/acc`` or ``<csv_id>/mae``, ``<csv_id>/n`` and the total ``loss``.
    """
    total: Optional[Tensor] = None
    stats: Dict[str, float] = {}
    for spec in tasks:
        if spec.key not in targets:
            continue
        for csv_id, lg, tg in _task_parts(spec, logits[spec.key], targets[spec.key]):
            if tg.numel() == 0:
                continue
            lg = lg.float()
            if spec.kind == "cls":
                loss = F.cross_entropy(lg, tg.long())
                stats[f"{csv_id}/acc"] = (lg.argmax(-1) == tg).float().mean().item()
            else:
                pred = lg.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(pred, spec.to_unit(tg.float()))
                stats[f"{csv_id}/mae"] = (spec.from_logit(pred) - tg).abs().mean().item()
            stats[f"{csv_id}/loss"] = loss.item()
            stats[f"{csv_id}/n"] = float(tg.numel())
            w = 1.0 if weights is None else weights.get(csv_id, 1.0)
            total = w * loss if total is None else total + w * loss
    if total is None:
        # no labelled sample in this micro batch: a zero loss that still reaches every head
        total = sum(lg.sum() for lg in logits.values()) * 0.0
    stats["loss"] = total.item()
    return total, stats


def _spearman(a: Tensor, b: Tensor) -> float:
    if a.numel() < 3:
        return float("nan")
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


class SSLMetrics:
    """Accumulates SSL metrics over an evaluation pass.

    Classification: accuracy, balanced accuracy (mean recall over classes present), the majority-class accuracy as
    a trivial baseline, and the number of samples. Regression: Spearman correlation and MAE.

    Parameters
    ----------
    tasks : list of TaskSpec
    """

    def __init__(self, tasks: List[TaskSpec]) -> None:
        self.tasks = list(tasks)
        self.conf: Dict[str, Tensor] = {}
        self.reg: Dict[str, List[Tuple[Tensor, Tensor]]] = {}

    @torch.no_grad()
    def update(self, logits: Dict[str, Tensor], targets: Dict[str, Tensor]) -> None:
        for spec in self.tasks:
            if spec.key not in targets:
                continue
            for csv_id, lg, tg in _task_parts(spec, logits[spec.key], targets[spec.key]):
                if tg.numel() == 0:
                    continue
                if spec.kind == "cls":
                    k = spec.n_out
                    idx = tg.long() * k + lg.argmax(-1)
                    conf = torch.bincount(idx, minlength=k * k).view(k, k).cpu()
                    self.conf[csv_id] = self.conf.get(csv_id, 0) + conf
                else:
                    pred = spec.from_logit(lg.float().squeeze(-1))
                    self.reg.setdefault(csv_id, []).append((pred.cpu(), tg.float().cpu()))

    def compute(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for csv_id, conf in self.conf.items():
            conf = conf.double()
            support = conf.sum(dim=1)
            n = support.sum()
            present = support > 0
            out[f"{csv_id}/acc"] = float(conf.diagonal().sum() / n)
            out[f"{csv_id}/bacc"] = float((conf.diagonal()[present] / support[present]).mean())
            out[f"{csv_id}/major"] = float(support.max() / n)
            out[f"{csv_id}/n"] = float(n)
        for csv_id, rows in self.reg.items():
            pred = torch.cat([p for p, _ in rows])
            true = torch.cat([t for _, t in rows])
            out[f"{csv_id}/spearman"] = _spearman(pred, true)
            out[f"{csv_id}/mae"] = float((pred - true).abs().mean())
            out[f"{csv_id}/n"] = float(true.numel())
        return dict(sorted(out.items()))
