"""Budget shallow row comparisons through an inverted bank of distinct feature keys.

    RUNNER=study_selective_distinct_ivf GPUS=0,1,2 bash scripts/study_selective.sh a153_search \
        --profiles 1/4 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_distinct_ivf.py --name a153_search --summary st153_search

Only the shallow distance lookup changes, with K, P, trees, exact matches,
rank windows and neural logits held fixed. Each active set forms a single
deep context. Synchronized search times exclude other evidence and are not
end-to-end numbers.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor
from profile_selective import RESULTS, _clock
from tabicl._model._anchor_ivf import InvertedBank

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- One visible and one production inverted file
WIDTHS = (256, 1024)
PROBES = (2, 6, 16, 32)
MODES = ("exact",) + tuple(f"w{w}p{p}" for w in WIDTHS for p in PROBES)


def _overlap(a: Tensor, b: Tensor) -> float:
    """Recall of the exact row IDs at the reference cutoff, including arbitrary distance ties."""
    ordered = b.sort(1).values
    pos = torch.searchsorted(ordered, a.contiguous()).clamp_max(a.size(1) - 1)
    return float((ordered.gather(1, pos) == a).float().mean())


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    budget = args.budget
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, budget, args.penalty)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    hidden = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(hidden[:, :k].clone(), y[ids][None])

    temperature = clf.softmax_temperature
    def run() -> Tensor:
        with torch.autocast(x.device.type, enabled=amp):
            return read_context(model, active, hidden[:, k:], c)[0] / temperature

    scores, cost = ledger.measure(run)
    plain = visible.basis(scores)
    yield "exact", fair._read(plain, truth, path.ALL, args.penalty), cost
    queries = (bank[probes], query)
    books = visible.probe, visible.production
    log = RESULTS / args.name / f"search_{args.shard:02d}.jsonl"

    def report(key: str, build: float, elapsed: float, fraction: float, hit: float, recall: float) -> None:
        item = dict(seed=seed, n=n, k=k, p=p, q=len(query), method=key, build_ms=build, search_ms=elapsed,
                    total_ms=build + elapsed, fraction=fraction, hit=hit, recall=recall)
        with log.open("a") as fp:
            print(json.dumps(item), file=fp)

    def exact() -> tuple:
        return tuple(b.neighbors(z) for b, z in zip(books, queries))

    t0 = _clock()
    refs = exact()
    report("exact", 0., (_clock() - t0) * 1000, 1., 1., 1.)
    for width in WIDTHS:
        t0 = _clock()
        files = []
        for b in books:
            keys = index.normalize(b.book.x[b.tied.representative])
            memory = replace(index.memory, bank=keys, labels=keys.new_zeros(len(keys), dtype=torch.long))
            files.append(InvertedBank.build(memory, seed, width))
        build = (_clock() - t0) * 1000
        for number in PROBES:
            t0 = _clock()
            near = []
            seen = total = 0
            for b, archive, z in zip(books, files, queries):
                features = b.mapping.apply(z) if b.mapping is not None else z
                near.append(archive.search(features, 64, number))
                groups, cells = archive.ids.shape
                paths = min(groups, max(number, math.ceil(near[-1].size(1) / (archive.size // groups))))
                limit = max(1, (1 << 24) // (paths * cells * max(1, math.ceil(archive.keys.size(2) / 32))))
                seen += groups * len(z)
                for where in z.split(limit):
                    seen += 32 * cells * math.ceil((len(where) * paths + (groups - 1) * 31) / 32)
                total += archive.size * len(z)
            ms = (_clock() - t0) * 1000
            name = f"w{width}p{number}"
            report(name, build, ms, seen / total, _overlap(refs[1][:, :1], near[1][:, :1]),
                   _overlap(refs[1], near[1]))
            cal = plain[0] | books[0].tied.terms(scores[:p], near[0], "unique")
            test = plain[1] | books[1].tied.terms(scores[p:], near[1], "unique")
            yield name, fair._read((cal, test), truth, path.ALL, args.penalty), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Measure precision, candidate counts, replay cost and accuracy on the same tables."""
    args = path.parser().parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        files = (RESULTS / args.name).glob("search_*.jsonl")
        data = pd.DataFrame([json.loads(line) for f in files for line in f.read_text().splitlines()])
        if (data.duplicated(["seed", "n", "k", "method"]).any()
                or len(data) != len(pd.read_csv(RESULTS / args.summary / "pairs.csv"))):
            raise ValueError("Incomplete paired retrieval grid")
        data.to_csv(RESULTS / args.summary / "search.csv", index=False, mode="x")
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
