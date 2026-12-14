"""Audit U-only vs restored neighborhood labels with a single model per measurement.

    python scripts/measure_selective_omitted.py --name example --collection development --devices 0 \
        --points full fullcomplete subset25 only25 completelate25 completeresolution25 p25 p50 --seeds 17 --execute
    python scripts/measure_selective_omitted.py --name example --summary summary_example
    python scripts/measure_selective_omitted.py --audit --name example --out access_example
    python scripts/measure_selective_omitted.py --tail --name example --out tail_example

Here --collection uci means extension_295. Each table is materialized by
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

import _selective_omitted_reader as reach
import measure_selective_extension as entry


# ---- Keep earlier commands, table registration and worker hashes independent.
ENTRY = Path(entry.__file__)
PARENT = entry._manifest


def _manifest(args: argparse.Namespace, task: dict) -> dict:
    meta = PARENT(args, task)
    for file in [ENTRY, Path(reach.__file__), Path(reach.omitted.__file__)]:
        meta["hashes"][str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    return meta


@contextmanager
def _session() -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(patch.dict(entry.readers.FULL, reach.FULL))
        stack.enter_context(entry._session())
        stack.enter_context(patch.dict(entry.study.TERMS, dict.fromkeys(reach.POINTS)))
        stack.enter_context(patch.object(entry.study, "_estimator", reach._estimator))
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
