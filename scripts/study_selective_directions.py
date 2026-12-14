"""Is the posterior a local distance signal or a particular hidden-space direction?

    RUNNER=study_selective_directions GPUS=1,2 bash scripts/study_selective.sh a164_geometry \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs
    python scripts/study_selective_anchor.py --name a164_geometry --summary st164_geometry

Every arm uses the same active and omitted rows, posterior and K+Q states.
Signed permutations keep the entire message Gram matrix. Non-isometric
substitutions are scaled to have equal active energy, with no averaging
over queries. Two nulls separately destroy the address match on K or Q.
"""

from __future__ import annotations

import argparse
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


# ---- Fixed message magnitude and active labels
ARMS = (
    "base", "align", "negative", "reverse", "flip", "orth", "orthb", "orthc", "different",
    "target", "residual", "constant", "stretch", "split", "combined", "multiple", "permuteK", "permuteQ",
)
MODES = tuple(tag + end for tag in ARMS for end in ("raw", "blend"))


def _variations(
    h: Tensor, prior: Tensor, design: dict, fitted: OmittedPrior, label_map: Tensor, k: int, seed: int,
) -> Iterator[tuple[str, Tensor]]:
    fit = Pullback.fit(h[:k], prior[:k])
    message = fit.message(h, prior)
    gen = torch.Generator(device=h.device).manual_seed(seed + 892)
    norm = torch.linalg.vector_norm(message[:k])

    def match(delta: Tensor) -> Tensor:
        return delta * (norm / torch.linalg.vector_norm(delta[:k]).clamp_min(1e-7))

    def rotate(delta: Tensor) -> Tensor:
        cols = torch.randperm(h.size(1), generator=gen, device=h.device)
        signs = 2 * torch.randint(2, (h.size(1),), generator=gen, device=h.device) - 1
        return delta[:, cols] * signs

    def project(value: Tensor) -> Tensor:
        return Pullback.fit(h[:k], value[:k]).message(h, value)

    yield "base", torch.zeros_like(message)
    yield "align", message
    yield "negative", -message
    yield "reverse", torch.cat((-message[:k], message[k:]))
    yield "flip", torch.cat((message[:k], -message[k:]))
    first, second, third = rotate(message), rotate(message), rotate(message)
    yield "orth", first
    yield "orthb", second
    yield "orthc", third
    yield "different", torch.cat((first[:k], second[k:]))
    contrast = prior - fit.offset
    yield "target", match(contrast @ label_map)
    yield "residual", match((contrast - (h.float() - fit.center) @ fit.read) @ label_map)
    unit = message / torch.linalg.vector_norm(message, dim=1, keepdim=True).clamp_min(1e-7)
    yield "constant", match(unit)
    size = torch.linalg.vector_norm(message, dim=1, keepdim=True)
    yield "stretch", match(message * size)

    # Separate the fitted contributions, preserving their original signs.
    pieces = []
    for prefixes in (("pool",), ("pair", "exact"), ("tree",)):
        block = torch.zeros_like(prior)
        for key, weight in zip(fitted.reader.names, fitted.reader.weights):
            if key.startswith(prefixes):
                block = block + design[key] * weight
        pieces.append(block)
    detail = torch.cat(pieces, 1)
    yield "split", match(project(detail))
    yield "combined", match(project(torch.cat((prior, detail), 1)))
    yield "multiple", match(sum(project(item) for item in pieces))

    bad = torch.randperm(k, generator=gen, device=h.device)
    fake = torch.randint(k, (len(h) - k,), generator=gen, device=h.device)
    yield "permuteK", torch.cat((message[bad], message[k:]))
    yield "permuteQ", torch.cat((message[:k], message[fake]))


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
    design = fitted._design(fitted.index, fitted.offset, fitted.tree, target)
    prior = fitted.reader.apply(design)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")

    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
    label_map = model.y_encoder.weight[:, :c].T.float()

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    for tag, message in _variations(h, prior, design, fitted, label_map, k, seed):
        scores, cost = predict(*write_contrast(active, h[k:], message, args.gain, args.gain))
        yield tag + "raw", scores, cost
        yield tag + "blend", .75 * scores + .25 * prior[k:], cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def main() -> None:
    """Audit shared and scrambled row-coordinate maps."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra_files = ("study_selective_dual_share.py", "study_selective_probe_free.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
