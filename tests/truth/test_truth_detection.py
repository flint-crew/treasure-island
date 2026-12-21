"""
Blind source finding of simulated point sources, in the noise that the default
mode assumes: which sources are found, what is found that is not there, and
when two sources that are close together are found as two.

The limits were checked with eight realisations of the noise, not only the one
that is used. What was seen in those is given with each.
"""

from __future__ import annotations

import pytest

import simulate

pytestmark = pytest.mark.truth

# The fewest of the 144 sources that have to be found. A source is found when its
# brightest pixel is above the seed clip of 5, which is 84% of those with a peak
# of 6 and 98% of those with a peak of 7. Seen: 119 to 136, 141 to 144, and all
# 144 from a peak of 8
COMPLETENESS = {6: 105, 7: 135, 8: 142, 10: 143, 20: 143}


@pytest.mark.parametrize("snr", simulate.POINT_SNRS)
def test_completeness(snr):
    metrics = simulate.point_metrics(snr)
    if metrics["found"] < COMPLETENESS[snr]:
        raise AssertionError(
            f"only {metrics['found']} of 144 sources with a peak of {snr} were found"
        )
    # peaks of the noise, of which there is about one per image. Seen: 0 to 3
    if metrics["other_detections"] > 5:
        raise AssertionError(
            f"{metrics['other_detections']} detections are not at a source"
        )


@pytest.mark.parametrize("snr", [8, 10, 20])
def test_uncertainties_of_faint_sources(snr):
    """
    Fainter sources are left out, as only those that the noise makes brighter
    are found: their fluxes are too high and scatter less than their
    uncertainty. Seen from a peak of 8: ratios of 0.90 to 1.13
    """
    metrics = simulate.point_metrics(snr)
    wrong = []
    for name in ["ra", "dec", "peak_flux"]:
        if metrics["measured_" + name] < 0.95 * metrics["found"]:
            wrong.append(
                f"only {metrics['measured_' + name]} have an uncertainty of {name}"
            )
        ratio = metrics["ratio_" + name]
        if not 0.8 < ratio < 1.25:
            wrong.append(
                f"the uncertainty of {name} is wrong by a factor of {ratio:.2f}"
            )
    # Seen from a peak of 10: -0.16 to 0.29, and up to 0.31 at a peak of 8
    if snr >= 10 and not abs(metrics["bias_peak_flux"]) < 0.5:
        wrong.append(f"peak_flux is biased by {metrics['bias_peak_flux']:+.2f}")
    if wrong:
        raise AssertionError(f"peak of {snr}: " + "; ".join(wrong))


def test_false_detections():
    """
    Four images of noise, of 1200 x 1200 pixels each. About one peak of the noise
    per image is above the seed clip. Seen in sets of four images: 0 to 10
    """
    detections = simulate.noise_metrics()["false_detections"]
    if detections > 12:
        raise AssertionError(f"{detections} sources were found in images of noise")


@pytest.mark.parametrize("snr", simulate.PAIR_SNRS)
@pytest.mark.parametrize("separation", [1.0, 1.2, 1.5, 2.0, 3.0])
def test_close_pairs_are_two_components(snr, separation):
    """
    Two equal point sources that are a beam or more apart have two peaks, and
    must be found as two components. Seen: 99 or 100 of 100 pairs, and 90 to 97
    for the faint pairs that are one beam apart, where the dip between them can
    be lost in the noise.

    Closer pairs have one peak and are found as one component: how many of those
    are separated is only recorded, in tests/pinned/reference/truth_metrics.ecsv
    """
    needed = 85 if (separation, snr) == (1.0, 20) else 97
    metrics = simulate.pair_metrics(snr, separation)
    if metrics["two_components"] < needed:
        raise AssertionError(
            f"only {metrics['two_components']} of 100 pairs that are {separation} "
            f"beams apart, with peaks of {snr}, were found as two components: {metrics}"
        )
