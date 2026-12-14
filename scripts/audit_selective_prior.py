"""Look for exact repeated synthetic tasks before interpreting validation scores.

On A800 in the tabicl environment:
    python scripts/audit_selective_prior.py --name prior_long02 --sources rars_long01 rars_long02

File-level hashes can disagree when only one task in a 64-task file repeats.
This audits individual feature and target tensors, excluding padding and the
choice of support length. It never writes to a prior or checkpoint directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import torch


# ---- Input layout
PRIOR = Path("/data/yzk/tableicl/prior")
OUTPUT = Path("/data/yzk/tabicl/results/selective")


def _tasks(path: Path) -> list[str]:
    """Use all real rows, feature columns and labels in each saved GP16 task."""
    batch = torch.load(path, map_location="cpu", weights_only=True)
    x, y = batch["X"], batch["y"]
    if not x.is_nested or not y.is_nested or int(batch["batch_size"]) != 64:
        raise ValueError(f"Expected an unmodified GP16 nested prior at {path}")
    digests = []
    for i, (d, n) in enumerate(zip(batch["d"].tolist(), batch["seq_lens"].tolist())):
        features = x[i][:n, :d].contiguous()
        labels = y[i][:n].contiguous()
        if features.shape != (n, d) or labels.shape != (n,):
            raise ValueError(f"Unexpected task shape in {path} at {i}")
        digest = hashlib.sha256(f"{d},{n}|".encode())
        digest.update(features.float().numpy().tobytes())
        digest.update(labels.long().numpy().tobytes())
        digests.append(digest.hexdigest())
    return digests


# ---- Report exact repeats without exporting any task records
def main() -> None:
    """Record overlap by split. Reject leakage across training and validation in a source."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", required=True, nargs="+")
    p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="For a smoke test use the first M files of each split")
    args = p.parse_args()
    if not 1 <= args.workers <= 16 or args.limit < 0 or len(set(args.sources)) != len(args.sources):
        p.error("Invalid worker count, limit or duplicate sources")
    if not args.name or any(Path(s).name != s or s in (".", "..") for s in [args.name, *args.sources]):
        p.error("Use unique single-component subdirectory names")
    torch.set_num_threads(1)
    output = OUTPUT / args.name
    output.mkdir(exist_ok=False, parents=True)
    seen, stats = {}, {}
    with ThreadPoolExecutor(args.workers) as pool:
        for source in args.sources:
            for split in ("val", "train"):
                key = f"{source}/{split}"
                files = sorted((PRIOR / key).glob("batch_*.pt"))
                if args.limit:
                    files = files[:args.limit]
                if not files:
                    raise ValueError(f"No files in {key}")
                counts = Counter(itertools.chain.from_iterable(pool.map(_tasks, files)))
                if sum(counts.values()) != 64 * len(files):
                    raise ValueError(f"Task count mismatch in {key}")
                seen[key] = set(counts)
                stats[key] = dict(files=len(files), tasks=sum(counts.values()), unique=len(counts))
                print(key, stats[key], flush=True)
    overlap = {f"{a} vs {b}": len(seen[a] & seen[b]) for a, b in itertools.combinations(seen, 2)}
    print(overlap, flush=True)
    with (output / "audit.json").open("x") as fp:
        json.dump(dict(args=vars(args), counts=stats, overlap=overlap), fp, indent=2)
    if any(seen[f"{s}/val"] & seen[f"{s}/train"] for s in args.sources):
        raise ValueError("Exact training and validation task overlap detected")


if __name__ == "__main__":
    main()
