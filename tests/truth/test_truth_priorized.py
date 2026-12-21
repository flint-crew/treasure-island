"""
Priorized fitting of simulated extended sources, from a catalogue of their true
parameters, in the noise that the default mode assumes: are the measurements
where the sources were put, to within their uncertainties?

The limits are those of tests/truth/test_truth_blind.py. In eight realisations
of the noise the ratios were 0.90 to 1.12 and the biases up to 0.35.
"""

from __future__ import annotations

import pytest

import simulate

pytestmark = pytest.mark.truth

FITTED = {
    1: ["peak_flux", "int_flux"],
    2: ["peak_flux", "int_flux", "ra", "dec"],
    3: ["peak_flux", "int_flux", "ra", "dec", "a", "b", "pa"],
}


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_priorized(stage):
    metrics = simulate.priorized_metrics(stage)
    if metrics["sources"] != 144:
        raise AssertionError(f"{metrics['sources']} of 144 sources were fitted")
    wrong = []
    for name in FITTED[stage]:
        if metrics["measured_" + name] < 0.95 * metrics["sources"]:
            wrong.append(
                f"only {metrics['measured_' + name]} have an uncertainty of {name}"
            )
        ratio = metrics["ratio_" + name]
        if not 0.8 < ratio < 1.25:
            wrong.append(
                f"the uncertainty of {name} is wrong by a factor of {ratio:.2f}"
            )
        offset = metrics["bias_" + name]
        if not abs(offset) < 0.5:
            wrong.append(f"{name} is biased by {offset:+.2f} of its uncertainty")
    if wrong:
        raise AssertionError(f"stage {stage}: " + "; ".join(wrong))
