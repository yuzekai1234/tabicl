"""Measure support-learned conjunctions, optional rank invariants, and shuffled labels.

    python scripts/measure_selective_rules.py --name example --collection development --devices 0 \
        --points full fullrules subset25 only25 ruleslate25 rulesresolution25 p25 p50 --seeds 17 --execute
    python scripts/measure_selective_rules.py --name example --summary summary_example
    python scripts/measure_selective_rules.py --audit --name example --out access_example
    python scripts/measure_selective_rules.py --tail --name example --out tail_example

Here --collection uci means the seven sources of uci_260. Each table is materialized by
one subprocess with a versioned manifest, with the original timing and
deep-cost accounting. All contexts are single-view and probe-free.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

from torch import Tensor

import _selective_augmented_reader as reader
import _selective_rulebook as book
import measure_selective_augmented as previous
import measure_selective_extension as entry


# ---- Keep earlier commands, table registration and worker hashes independent.
ENTRY = Path(entry.__file__)
PARENT = previous._manifest
FALLBACK = reader._fit_cells
KINDS = ("rules", "pure", "plainrules", "placebo")
POINTS = {key + suffix: (key, rule) for key in KINDS for suffix, rule in reader.compact.RULES.items()}


def _cells(
    kind: str, x: Tensor, y: Tensor, c: int, seed: int, a: Tensor, b: Tensor,
) -> book.UnionRules | book.orbits.OrbitMemory:
    if kind not in KINDS:
        return FALLBACK(kind, x, y, c, seed, a, b)
    rules = book.RuleBook.fit(x, y, c, seed, shuffle=kind == "placebo")
    orbit = None if kind == "pure" else FALLBACK("orbit", x, y, c, seed, a, b)
    return book.UnionRules(rules, orbit, rules.read(a))


def _manifest(args: argparse.Namespace, task: dict) -> dict:
    meta = PARENT(args, task)
    for file in [ENTRY, Path(previous.__file__), Path(book.__file__)]:
        meta["hashes"][str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    return meta


@contextmanager
def _session() -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(patch.dict(reader.FULL, {"fullrules": "rules"}))
        stack.enter_context(patch.dict(reader.POINTS, POINTS))
        stack.enter_context(patch.object(reader, "KINDS", (*reader.KINDS, *KINDS)))
        stack.enter_context(patch.object(reader, "_fit_cells", _cells))
        stack.enter_context(previous._session())
        stack.enter_context(patch.object(entry.study, "_manifest", _manifest))
        stack.enter_context(patch.object(entry.measured, "__file__", __file__))
        yield


def main() -> None:
    """Route configuration, shard, summary or latency audit to one isolated session."""
    options = {"--audit": entry.audit.main, "--tail": entry.tail.main}
    keys = [k for k in options if k in sys.argv[1:]]
    if len(keys) > 1:
        raise ValueError("One operation at a time")
    with _session():
        if keys:
            sys.argv.remove(keys[0])
            options[keys[0]]()
        else:
            entry.measured.main()


if __name__ == "__main__":
    main()
