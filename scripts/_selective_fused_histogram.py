"""Isolate historical A184, A185 and A188 comparisons in a single worker.

New experiments use AnchorClassifier(fused_histogram=True) directly.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from unittest.mock import patch

from tabicl._model import _anchor_graph
from tabicl._model._anchor_fused_histogram import _advance, _histograms, _split


@contextmanager
def histogram_backend(enabled: bool) -> Iterator[None]:
    """Swap just two hot functions in an isolated, single-worker experiment."""
    if not enabled:
        yield
        return
    with patch.object(_anchor_graph, "_split", _split), patch.object(_anchor_graph, "_step", _advance):
        yield
