"""Run nested evidence ablations at a fixed deep budget.

    python scripts/study_selective_screen.py --name choices --collection followup --devices 1 \
        --seeds 17 --profiles 4 --kinds union both sparse strict shared --rules resolution guard --execute
    python scripts/report_selective_flops.py --name choices --summary choices_ledger

In the optional guard arm the reliability audit always uses the complete
unscreened design. Mask decisions are taken before evaluating any targets.
"""

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import _selective_screen as screening
import study_selective_polynomial as poly
from _selective_experiment import launch


# ---- Reuse the single-context controls and the detailed source diagnostics
@contextmanager
def _session() -> Iterator[None]:
    with poly._session(), patch.object(poly.sources, "Source", screening.Screen):
        yield


MODULES = (*poly.MODULES, poly, screening)


if __name__ == "__main__":
    launch(__file__, __doc__, kinds=tuple(screening.OPTIONS), writes=poly.entry.RULES,
           modules=MODULES, session=_session)
