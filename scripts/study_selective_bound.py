"""Run a registered worker with the CUDA row-batch fix in isolation.

    RUNNER=study_selective_bound GPUS=0 bash scripts/study_selective.sh a230_check \
        --role native --suites longdev --reader paired --profiles 1/4 --sample_seeds 17

The active deployment also runs unmodified grids. Preserve their hashes
and keep this scoped change in each new manifest. Does not change the
global PyTorch API, training runs or other processes.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

import benchmark_selective_scale as scale
from tabicl import _sdpa_batch
from tabicl._model import attention


class _Functions:
    """Use the safety cap for this one module, leaving all linear operations intact."""

    scaled_dot_product_attention = staticmethod(_sdpa_batch.bounded_sdpa)
    linear = staticmethod(attention.F.linear)
    _in_projection_packed = staticmethod(attention.F._in_projection_packed)


@contextmanager
def _bounded() -> Iterator[None]:
    original = scale._fingerprint

    def fingerprint(args: argparse.Namespace, jobs: list[dict]) -> dict:
        meta = original(args, jobs)
        for path in (Path(__file__), Path(_sdpa_batch.__file__)):
            meta["hashes"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        return meta

    with patch.object(scale, "_fingerprint", fingerprint), patch.object(attention, "F", _Functions):
        yield


def main() -> None:
    """Keep the original worker arguments and result format."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--role", choices=("scale", "native", "channels", "boost"), required=True)
    args, extra = parser.parse_known_args()
    sys.argv[1:] = extra
    if args.role == "native":
        import study_selective_native as runner
    elif args.role == "channels":
        import study_selective_write_sources as runner
    elif args.role == "boost":
        import study_selective_boost_write as runner
    else:
        runner = scale
    with _bounded():
        runner.main()


if __name__ == "__main__":
    main()
