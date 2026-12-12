"""Compare a class-space polar map with the regularized posterior inverse.

    RUNNER=study_selective_polar GPUS=3,4,5,6,7 bash scripts/study_selective.sh a166_polar \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs
    python scripts/study_selective_anchor.py --name a166_polar --summary st166_polar

Only K active rows estimate amplitude and orientation. Polar and random
metrics are computed in at most C dimensions. Neither needs to solve a
system as wide as the hidden states. The matched scale controls retain a
reference to the full ridge map and are for attribution only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from study_selective_dual_share import SHARE
from study_selective_probe_free import _choose
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows



# ---- Shared score-coordinate isometries
GAINS = (5, 10, 20, 40)
BASIS = ("polar", "label", "random", "fixed", "scaled")
ARMS = ("base", "align", "prob", "logits") + tuple(
    kind + str(gain) for kind in BASIS for gain in (*GAINS, 0)
)
MODES = tuple(tag + suffix for tag in ARMS for suffix in ("raw", "blend"))


def _orthogonal(x: Tensor) -> Tensor:
    """Return the polar factor on the non-degenerate class-contrast subspace."""
    gram = x @ x.T
    values, vectors = torch.linalg.eigh(gram)
    cutoff = (values.max() * 1e-6).clamp_min(1e-8)
    inv = torch.where(values > cutoff, values.clamp_min(1e-8).rsqrt(), 0.)
    return ((vectors * inv) @ vectors.T) @ x


def _variations(
    h: Tensor, prior: Tensor, labels: Tensor, k: int, seed: int, log: Path,
) -> Iterator[tuple[str, Tensor]]:
    fit = Pullback.fit(h[:k], prior[:k])
    reference = .5 * fit.message(h, prior)
    gen = torch.Generator(device=h.device).manual_seed(seed + 325)
    x = h[:k].float() - fit.center
    z = prior - fit.offset
    y = torch.nn.functional.one_hot(labels.long(), prior.size(1)).float()
    width, classes = h.size(1), prior.size(1)
    orient = _orthogonal(z[:k].T @ x)
    true = _orthogonal((y - y.mean(0)).T @ x)
    random = _orthogonal(torch.randn((classes, width), device=h.device, generator=gen))
    fixed = torch.eye(classes, width, device=h.device)
    radius = torch.linalg.vector_norm(x)
    norm = torch.linalg.vector_norm(reference[:k])
    raw = torch.linalg.vector_norm(z[:k])
    stats = dict(seed=seed, k=k, q=len(h) - k, classes=classes, width=width, ratio=float(norm / radius),
                 std=float(raw / k**.5))
    with log.open("a") as fp:
        print(json.dumps(stats), file=fp)

    def scale(delta: Tensor, target: Tensor) -> Tensor:
        return delta * (target / torch.linalg.vector_norm(delta[:k]).clamp_min(1e-7))

    yield "base", torch.zeros_like(reference)
    yield "align", reference
    prob = prior.softmax(1)
    prob = prob - prob[:k].mean(0)
    yield "prob", scale(prob @ _orthogonal(prob[:k].T @ x), norm)
    yield "logits", scale(z @ fit.write, norm)
    basis = {
        "polar": z @ orient,
        "label": z @ true,
        "random": z @ random,
        "fixed": z @ fixed,
        "scaled": (z / z[:k].std(0, correction=0).clamp_min(.1)) @ orient,
    }
    for key, delta in basis.items():
        for gain in (*GAINS, 0):
            yield key + str(gain), scale(delta, radius * gain / 100 if gain else norm)


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    bank, query = x[:n], x[n:]
    source = RankGroups.fit(bank, y, c, ids, probes, seed, pairs=False)
    if len(probes) or len(source.y) + k != n:
        raise ValueError("Every non-active row must be available to the input memory")
    target = torch.cat((bank[ids], query))
    fitted = OmittedPrior.fit(source.x, source.y, c, seed, args.inner)
    prior = fitted.read(target)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")

    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    log = anchor.RESULTS / args.name / f"norm_{args.shard:02d}.jsonl"
    for tag, message in _variations(h, prior, y[ids], k, seed, log):
        scores, cost = predict(*write_contrast(active, h[k:], message, 1., 1.))
        yield tag + "raw", scores, cost
        yield tag + "blend", .75 * scores + .25 * prior[k:], cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def main() -> None:
    """Compare projection scales and a true-label reference geometry."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra_files = ("study_selective_dual_share.py", "study_selective_probe_free.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
