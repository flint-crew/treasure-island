"""
The references in ``tests/pinned/reference`` are the ones that the tests use: a
reference that no test reads any more would never be compared with anything.
"""

import os

import pytest

import pinning
import test_pinned_aegean

pytestmark = pytest.mark.pinned


def test_no_other_references():
    expected = {"truth_metrics.ecsv", "public_api.txt", "program_options.txt"}
    for name, arguments in test_pinned_aegean.CASES.items():
        expected.add(f"{name}_comp.ecsv")
        if "--island" in arguments:
            expected.add(f"{name}_isle.ecsv")
    for name in ("bane_real", "bane_grid_box", "bane_fft"):
        expected |= {f"{name}_bkg.txt", f"{name}_rms.txt"}
    found = set(os.listdir(pinning.REFERENCE))
    if found != expected:
        raise AssertionError(
            f"references that no test uses: {sorted(found - expected)}; "
            f"references that are missing: {sorted(expected - found)}"
        )
