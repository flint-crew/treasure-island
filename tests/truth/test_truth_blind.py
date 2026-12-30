"""
Blind source finding of simulated extended sources: are the measurements where
the sources were put, to within their uncertainties?

Each mode is tested in the noise that it assumes. The default mode weights the
pixels as if they were correlated over the beam, and --nocov as if they were
independent, so neither has correct uncertainties in the other's noise.

The limits are for 144 sources, and were checked with eight realisations of the
noise, not only the one that is used:

- ratio, the scatter over the quoted uncertainty, is known to 6% and was 0.88 to
  1.13 where the uncertainties are right, so it has to be within 0.8 to 1.25.
- bias, the mean offset in units of the uncertainty, is known to 0.08 and was
  up to 0.26 where the measurements are not biased, so it has to be within 0.5.
"""

from __future__ import annotations

import pytest

import simulate

pytestmark = pytest.mark.truth

RATIO = (0.8, 1.25)
BIAS = 0.5


def check(metrics, columns=simulate.COLUMNS, ratio=True, bias=True):
    """
    Nearly all the sources must be found and have uncertainties, which must be
    right (ratio), around measurements that are not biased (bias)
    """
    if metrics["sources"] < 130:
        raise AssertionError(f"only {metrics['sources']} of 144 sources were found")
    wrong = []
    for name in columns:
        measured = metrics["measured_" + name]
        if measured < 0.95 * metrics["sources"]:
            wrong.append(f"only {measured} sources have an uncertainty of {name}")
        value = metrics["ratio_" + name]
        if ratio and not RATIO[0] < value < RATIO[1]:
            wrong.append(
                f"the uncertainty of {name} is wrong by a factor of {value:.2f}"
            )
        offset = metrics["bias_" + name]
        if bias and not abs(offset) < BIAS:
            wrong.append(f"{name} is biased by {offset:+.2f} of its uncertainty")
    if wrong:
        raise AssertionError("; ".join(wrong))


def test_default_mode_in_the_noise_it_assumes():
    """
    The noise is correlated as the fit assumes, which is sqrt(2) narrower than
    the beam
    """
    check(simulate.blind_metrics("model", True))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="When the noise is correlated as the beam, which is sqrt(2) wider than "
    "the fit assumes, the uncertainties of the position, the fluxes and the major "
    "axis are too small, by a factor of 1.2 to 1.4",
)
def test_default_mode_in_noise_correlated_as_the_beam():
    check(simulate.blind_metrics("beam", True), bias=False)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="In noise that is not correlated the default mode weights the pixels "
    "as if it were. Its uncertainties are too large, by a factor of 2.2 for the "
    "position and 1.5 for the peak flux, and the peak flux is 0.65 of its "
    "uncertainty too low and the major axis 1.05 too high. Such images need "
    "--nocov. Before the correlation had a floor the fits were wrong altogether: "
    "the measurements scattered by 14 times their uncertainties",
)
def test_default_mode_in_white_noise():
    check(simulate.blind_metrics("white", True))


def test_nocov_in_white_noise():
    """
    The uncertainties of --nocov, in the noise that it assumes. Its bias is the
    next test
    """
    check(simulate.blind_metrics("white", False), bias=False)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="With --nocov the peak flux of an extended source is 0.4 to 0.7 of its "
    "uncertainty too low, and its size and integrated flux 0.5 to 0.9 too high",
)
def test_nocov_in_white_noise_is_not_biased():
    check(simulate.blind_metrics("white", False), ratio=False)
