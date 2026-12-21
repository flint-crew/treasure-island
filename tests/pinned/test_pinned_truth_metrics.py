"""
Every number that the truth tests are made from, compared with those in
``tests/pinned/reference/truth_metrics.ecsv``.

The truth tests say whether these numbers are good enough. This says whether
they have moved, so that a change of method shows what it did to each of them:
how many sources are found, how many close pairs are separated, and how well the
uncertainties describe the scatter.

``ratio`` is the scatter of a measurement over its quoted uncertainty, which is 1
when the uncertainty is correct, ``bias`` is its mean offset from the truth in
units of the uncertainty, and ``measured`` is how many sources have an
uncertainty. See ``tests/simulate.py`` for the cases.

The ratios and biases are kept to four decimals and may move by 0.001. They are
of 144 sources, a few of which share an island with a peak of the noise, and the
fit of such a blend depends on the machine: they moved by up to 1e-6 between
builds of the linear algebra library. A count that changes at all is seen.
"""

from __future__ import annotations

import pytest
from astropy.table import Table

import pinning
import simulate

pytestmark = pytest.mark.pinned


def test_truth_metrics(update_pinned):
    metrics = simulate.all_metrics()
    table = Table(
        {
            "metric": list(metrics),
            "value": [round(float(v), 4) for v in metrics.values()],
        }
    )
    pinning.check_table(
        table, "truth_metrics", update_pinned, key=("metric",), atol=1e-3
    )
