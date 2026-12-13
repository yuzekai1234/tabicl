"""Execute the frozen chronological study documented in docs/selective_forex_plan.md.

    python scripts/study_selective_chronology.py --name chrono --collection forex_time --devices 1 3 5 \
        --profiles 4 --seeds 17 71 209 --kinds union both sparse --rules resolution --execute
    python scripts/study_selective_chronology.py --name chrono --summary chrono_ledger

No model or prediction-dependent task selection. The experiment hash also
includes the calendar inventory and the implementation of evidence screening.
"""

from contextlib import contextmanager
import sys
from typing import Iterator
from unittest.mock import patch

import _selective_chronology as data
import _selective_experiment as experiment
import report_selective_flops as report
import study_selective_screen as screening


# ---- A small adapter to retain the original ledger and one-view worker
@contextmanager
def _collection(module) -> Iterator[None]:
    base = experiment.baseline
    with (patch.object(experiment, "COLLECTIONS", (module.SUITE,)),
          patch.object(experiment, "_inventory", module.inventory),
          patch.object(base, "_inventory", module.inventory),
          patch.object(base.ext, "TABLES", module.tables)):
        yield


def main() -> None:
    """Run the worker or summarize its complete ledger in a fresh directory."""
    from types import SimpleNamespace

    with _collection(data):
        if "--summary" in sys.argv[1:]:
            report.main()
        else:
            manifest = SimpleNamespace(__file__=str(data.CATALOG))
            modules = (*screening.MODULES, screening, data, manifest)
            experiment.launch(__file__, __doc__, kinds=tuple(screening.screening.OPTIONS),
                              writes=screening.poly.entry.RULES, modules=modules, session=screening._session)


if __name__ == "__main__":
    main()
