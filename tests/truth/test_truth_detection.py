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


# With every initialiser, which the default does not use: the fewest of 100
# pairs that have to be found as two components. Seen, in five realisations of
# the noise, with what the default finds of them after it: 87 to 95 (96 to 98)
# and 98 to 100 (99 to 100) of the faint pairs that have a maximum each, and
# of the pairs that have one maximum 64 to 69 (0 to 3), 99 to 100 (92 to 96),
# 75 to 81 (none) and 99 to 100 (none)
INITIALISER_PAIRS = {
    (8, 1.2): 80,
    (10, 1.2): 93,
    (20, 0.8): 55,
    (20, 1.0): 95,
    (60, 0.6): 65,
    (60, 0.8): 96,
}
# and the fewest of 100 sources that are longer than the beam that have to be
# found as one. Seen: 94 to 100 (59 to 71) and 98 to 100 (96 to 100)
LONG_SOURCES = {(8, 2.0): 88, (10, 1.5): 93}


@pytest.mark.parametrize("snr, separation", simulate.INITIALISER_PAIRS)
def test_initialisers_find_close_pairs(snr, separation):
    """
    With every initialiser the fit of two components is chosen over that of
    one if it is the better for its parameters. Two faint sources that have a
    maximum each must not be lost to one component that lies over both, and
    two that are too close to have a maximum each can be found
    """
    metrics = simulate.pair_metrics(
        snr, separation, initialisers=simulate.EVERY_INITIALISER
    )
    if metrics["two_components"] < INITIALISER_PAIRS[snr, separation]:
        raise AssertionError(
            f"only {metrics['two_components']} of 100 pairs that are {separation} "
            f"beams apart, with peaks of {snr}, were found as two components: {metrics}"
        )


@pytest.mark.parametrize("snr, major", simulate.LONG_SOURCES)
def test_initialisers_do_not_split_a_long_source(snr, major):
    """
    One faint source that is longer than the beam is as much like two sources
    as it is like one. It must be found as one: the default finds two maxima
    in a third of those of 2 beams and 8 sigma, and gives each a component
    """
    metrics = simulate.long_source_metrics(
        snr, major, initialisers=simulate.EVERY_INITIALISER
    )
    if metrics["one_component"] < LONG_SOURCES[snr, major]:
        raise AssertionError(
            f"only {metrics['one_component']} of 100 sources of {major} by 1 beams, "
            f"with a peak of {snr}, were found as one component: {metrics}"
        )
