"""
Test the initial guesses of _island_fit.py, and the choice between their fits.

An island is cut out of an image that is made here, so that what is in it is
known: where its sources are, and how many. Most of the images have no noise.
"""

from __future__ import annotations

import dataclasses

import lmfit
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from AegeanTools import _island_fit as island_fit
from AegeanTools.wcs_helpers import Beam

# the FWHM of the beam in pixels, and the beam
BEAM = 5.0
ROUND = Beam(BEAM, BEAM, 0.0)
# The peaks are the only guess of an island, unless more are asked for
PEAKS = island_fit.FitOptions(innerclip=5, outerclip=4)
# and most of these tests ask for every initialiser
OPTIONS = dataclasses.replace(PEAKS, initialisers=tuple(island_fit.INITIALISERS))


class Helper:
    """What a guess asks of a WCS helper: the beam in pixels"""

    def __init__(self, beam=BEAM):
        self.beam = beam

    def get_psf_pix2pix(self, x, y):
        return self.beam, self.beam, 0.0


def gaussian(shape, row, col, peak, a, b=None, pa=0.0):
    """A gaussian with a FWHM of a and b pixels, whose major axis is pa from the rows"""
    b = a if b is None else b
    x, y = np.indices(shape)
    cos, sin = np.cos(np.radians(pa)), np.sin(np.radians(pa))
    major = (x - row) * cos + (y - col) * sin
    minor = (x - row) * sin - (y - col) * cos
    return peak * np.exp(-4 * np.log(2) * ((major / a) ** 2 + (minor / b) ** 2))


def noise(shape, seed):
    """Noise with an rms of 1, which is correlated between pixels as the fit takes it to be"""
    image = np.random.default_rng(seed).normal(size=shape)
    image = gaussian_filter(image, BEAM * island_fit.FWHM2CC / 2, mode="wrap")
    return image / image.std()


def island_at(image, row, col, beam=BEAM):
    """The island of an image, with a noise of 1, that has the pixel at (row, col)"""
    rms = np.ones(image.shape)
    for data, xmin, xmax, ymin, ymax in island_fit.flood(image, rms, 5, 4):
        inside = xmin <= row < xmax and ymin <= col < ymax
        if inside and np.isfinite(data[int(row) - xmin, int(col) - ymin]):
            return island_fit.Island(
                number=1,
                data=data,
                rms=rms[xmin:xmax, ymin:ymax],
                bkg=np.zeros(data.shape),
                curvature=island_fit.curvature(image, xmin, xmax, ymin, ymax),
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                pixbeam=Beam(beam, beam, 0.0),
            )
    raise AssertionError(f"no island at ({row}, {col})")


def sources_of(*sources, shape=(81, 81), seed=None, beam=BEAM):
    """
    The island of some sources, each (row, column, peak, FWHM in beams) with the
    row and the column from the middle of the image, and where they are in it
    """
    image = np.zeros(shape) if seed is None else noise(shape, seed)
    middle = np.array(shape) // 2
    places = []
    for row, col, peak, width in sources:
        place = middle + (row, col)
        image += gaussian(shape, *place, peak, width * beam)
        places.append(place)
    island = island_at(image, *places[0], beam=beam)
    return island, np.array(places) - (island.xmin, island.ymin)


def components(params):
    """(amp, xo, yo, sx, sy, theta) of each component of a model"""
    return np.array(
        [
            [
                params[f"c{i}_{name}"].value
                for name in ("amp", "xo", "yo", "sx", "sy", "theta")
            ]
            for i in range(int(params["components"].value))
        ]
    )


def fitted(island, options=OPTIONS, **kwargs):
    """The model that fit_island ends with, and its flags"""
    kept = {}

    def convert(island, result, model, is_flag, options, wcshelper):
        kept.update(model=model, flags=is_flag)
        return [model]

    helper = Helper(island.pixbeam.a)
    island_fit.fit_island(island, options, helper, convert=convert, **kwargs)
    return kept["model"], kept["flags"]


def near(found, places, within):
    """Each place has a component of its own within that many beams"""
    if len(found) != len(places):
        return False
    apart = np.hypot(*(found[:, None, 1:3] - places[None, :, :]).transpose(2, 0, 1))
    return bool(
        len(set(apart.argmin(axis=0))) == len(places)
        and np.all(apart.min(axis=0) <= within * BEAM)
    )


##
# The limits of a component
##
def test_pixel_loss():
    """The peak of a source at the corner of a pixel, over the value of that pixel"""
    for beam, loss in ((3.5, 1.120), (5.0, 1.057), (10.0, 1.014)):
        found = island_fit.pixel_loss(Beam(2 * beam, beam, 30.0))
        if abs(found - loss) > 1e-3:
            raise AssertionError(f"{found} for a minor axis of {beam} pixels")
        corner = gaussian((5, 5), 2.5, 2.5, 1.0, beam)[2, 2]
        if abs(found * corner - 1) > 1e-6:
            raise AssertionError("not what a source at a corner loses")


@pytest.mark.parametrize("beam", [3.5, 5.0])
def test_a_bright_source_between_pixels_is_within_its_limits(beam):
    """
    The amplitude of a source may be as far above its brightest pixel as the
    peak of a source at the corner of a pixel is. With 5% above the pixel, a
    source of 1000 sigma in a beam of 3.5 pixels could not reach its peak
    """
    shape = (61, 61)
    image = gaussian(shape, 30.5, 30.5, 1000.0, beam)
    island = island_at(image, 30, 30, beam=beam)
    (params,) = island_fit.guess_peaks(island, OPTIONS, Helper(beam))
    if not params["c0_amp"].max > 1000:
        raise AssertionError(f"the amplitude can only reach {params['c0_amp'].max}")
    for options in (PEAKS, OPTIONS, dataclasses.replace(OPTIONS, docov=False)):
        model, _ = fitted(island, options)
        if model["components"].value != 1 or abs(model["c0_amp"].value - 1000) > 1:
            raise AssertionError(f"an amplitude of {model['c0_amp'].value}")


def test_add_component_brings_a_start_within_the_limits():
    params = lmfit.Parameters()
    limits = dict(
        peak=20.0,
        xo=4.2,
        yo=6.9,
        rms=1.0,
        pixbeam=Beam(BEAM, BEAM, 0.0),
        shape=(11, 15),
        innerclip=5,
        outerclip=4,
        flag=0,
        fitted=True,
    )
    island_fit.add_component(params, 0, **limits)
    island_fit.add_component(params, 1, start=(1e3, 1e-3, 1e3, 40.0), **limits)
    island_fit.add_component(params, 2, start=(-5.0, 3.0, 2.5, -70.0), **limits)
    for name in ("amp", "sx", "sy"):
        beam, high, low = (params[f"c{i}_{name}"] for i in range(3))
        if (high.min, high.max, low.min, low.max) != (beam.min, beam.max) * 2:
            raise AssertionError(f"the limits of {name} depend on where it starts")
        for start in (high, low):
            if not start.min < start.value < start.max:
                raise AssertionError(f"{name} starts at {start.value}, at a limit")
    # the position is where it was given, and the major axis is the longer one
    if (params["c1_xo"].value, params["c1_yo"].value) != (4.2, 6.9):
        raise AssertionError("a component does not start where it was put")
    if params["c1_xo"].max - 4.2 != pytest.approx(0.5 * np.hypot(BEAM, BEAM)):
        raise AssertionError(
            "a component can not move by half the diagonal of the beam"
        )
    for i in (1, 2):
        if not params[f"c{i}_sx"].value >= 1.01 * params[f"c{i}_sy"].value:
            raise AssertionError("the major axis does not start as the longer one")
    if (params["c1_theta"].value, params["c2_theta"].value) != (40.0, -70.0):
        raise AssertionError("the angle is not the one that was given")


##
# The prominent peaks
##
def test_prominences():
    """Each maximum, by how far it is above the saddle to a higher one"""
    nan = np.nan
    values = np.array(
        [
            [nan, 1.0, 2.0, 1.0, nan, nan, nan],
            [1.0, 5.0, 3.0, 4.0, 1.5, 2.5, nan],
            [nan, 1.0, 2.0, 1.0, nan, nan, 9.0],
        ]
    )
    found = island_fit.prominences(values)
    expected = np.full(values.shape, nan)
    # 9 is the highest. 5 is joined to it through the 1.5, and 4 to 5 through
    # the 3 between them. 2.5 is next to the 9, so it is no maximum
    expected[2, 6], expected[1, 1], expected[1, 3] = np.inf, 5.0 - 1.5, 4.0 - 3.0
    if not np.array_equal(found, expected, equal_nan=True):
        raise AssertionError(f"prominences of {found}")

    # of two equal maxima the first in the image is the higher one
    twins = island_fit.prominences(np.array([[3.0, 1.0, 3.0]]))
    if not np.array_equal(twins, [[np.inf, nan, 2.0]], equal_nan=True):
        raise AssertionError(f"prominences of {twins} for two equal maxima")


def dome(*bumps, sign=1):
    """
    A source of six beams and 20 sigma, with bumps of (row, column, height) on
    it that are narrower than the beam, as the noise makes them
    """
    shape = (61, 61)
    image = gaussian(shape, 30, 30, 20.0, 6 * BEAM)
    for row, col, height in bumps:
        image += gaussian(shape, row, col, height, 3.0)
    return island_at(sign * image, 30, 30)


def test_guess_prominent():
    """
    Only the maxima that stand 3 sigma above their saddle get a component, and
    the highest. The peaks give one to every maximum
    """
    island = dome((24, 30, 2.0), (30, 24, 2.0), (36, 30, 6.0), (30, 30, 5.0))
    (peaks,) = island_fit.guess_peaks(island, OPTIONS, Helper())
    (prominent,) = island_fit.guess_prominent(island, OPTIONS, Helper())
    if peaks["components"].value != 4:
        raise AssertionError(f"{peaks['components'].value} components at the peaks")
    found = components(prominent)
    # the highest first
    kept = [(30 - island.xmin, 30 - island.ymin), (36 - island.xmin, 30 - island.ymin)]
    if [tuple(c[1:3]) for c in found] != kept:
        raise AssertionError(f"prominent maxima at {found[:, 1:3]}")
    # they have the limits that the peaks give them
    for name in ("amp", "sx", "xo"):
        for i in range(2):
            mine, other = prominent[f"c{i}_{name}"], peaks[f"c{i}_{name}"]
            if (mine.value, mine.min, mine.max) != (other.value, other.min, other.max):
                raise AssertionError(f"{name} is not as the peaks give it")

    # it is no other guess than that of the peaks if every maximum is prominent
    island = dome((36, 30, 6.0), (30, 30, 5.0))
    if island_fit.guess_peaks(island, OPTIONS, Helper())[0]["components"].value != 2:
        raise AssertionError("not two maxima")
    if island_fit.guess_prominent(island, OPTIONS, Helper()) != []:
        raise AssertionError("a guess that is the one of the peaks")
    # or if there is one maximum
    island, _ = sources_of((0, 0, 30.0, 1))
    if island_fit.guess_prominent(island, OPTIONS, Helper()) != []:
        raise AssertionError("a guess for an island of one maximum")


def test_guess_prominent_of_a_negative_island():
    """Its summits are minima, and the deepest of them is kept"""
    island = dome((24, 30, 2.0), (30, 30, 5.0), sign=-1)
    (peaks,) = island_fit.guess_peaks(island, OPTIONS, Helper())
    (prominent,) = island_fit.guess_prominent(island, OPTIONS, Helper())
    found = components(prominent)
    deepest = (30 - island.xmin, 30 - island.ymin)
    if peaks["components"].value != 2 or len(found) != 1:
        raise AssertionError(f"{len(found)} components for a negative island")
    if tuple(found[0, 1:3]) != deepest or found[0, 0] != island.data[deepest]:
        raise AssertionError(f"a component of {found[0]}")


##
# The mixture of gaussians
##
def test_mixture_of_one_is_the_moments():
    shape = (81, 81)
    weights = gaussian(shape, 40.3, 37.6, 100.0, 12.0, 6.0, pa=30.0)
    weights[weights < 4] = 0
    ((amp, xo, yo, sx, sy, theta),) = island_fit.mixture(weights, 1, ROUND)
    if np.hypot(xo - 40.3, yo - 37.6) > 0.05:
        raise AssertionError(f"a centroid of ({xo}, {yo})")
    if abs((theta - 30 + 90) % 180 - 90) > 1:
        raise AssertionError(f"an angle of {theta}")
    # smaller than the source, as its wings are below the clip
    truth = np.array([12.0, 6.0]) * island_fit.FWHM2CC
    if not np.all((0.8 * truth < (sx, sy)) & ((sx, sy) < truth)):
        raise AssertionError(f"sigmas of {sx} and {sy}, for {truth}")
    if not 0.9 * 100 < amp < 1.3 * 100:
        raise AssertionError(f"an amplitude of {amp}")


@pytest.mark.parametrize(
    "apart, ratio, within",
    [
        # two equal sources that have one maximum between them
        (0.8, 1, 0.1),
        # a faint source that is a shoulder of a bright one
        (1.2, 10, 0.3),
        (1.0, 3, 0.2),
    ],
)
def test_mixture_of_two_finds_a_blend(apart, ratio, within):
    half = 0.5 * apart * BEAM
    island, places = sources_of((0, -half, 100.0, 1), (0, half, 100.0 / ratio, 1))
    if np.count_nonzero(island.curvature == -1) != 1:
        raise AssertionError("the blend has more than one maximum")
    found = island_fit.mixture(np.nan_to_num(island.data), 2, ROUND)
    if not near(np.array(found), places, within):
        raise AssertionError(f"components at {[c[1:3] for c in found]}: {places}")
    if not found[0][0] > found[1][0]:
        raise AssertionError("the brightest component is not the first")


def test_mixture_without_flux():
    if island_fit.mixture(np.zeros((5, 5)), 2, ROUND) is not None:
        raise AssertionError("gaussians of an island without flux")


def test_gaussian_axes():
    """The axes of a gaussian of the model, one sigma long, and of the beam"""
    sx, sy, theta = 4.0, 2.5, 35.0
    x, y = np.indices((81, 81))
    model = island_fit.elliptical_gaussian(x, y, 1.0, 40.0, 40.0, sx, sy, theta)
    offsets = np.stack([x.ravel() - 40.0, y.ravel() - 40.0], axis=1)
    covariance = (offsets * model.ravel()[:, None]).T @ offsets / model.sum()
    axes = island_fit.gaussian_axes(sx, sy, theta)
    if not np.allclose(axes @ axes.T, covariance, atol=1e-6):
        raise AssertionError("not the covariance of the gaussian of the model")
    if not np.allclose(np.hypot(*axes), (sx, sy)):
        raise AssertionError("the axes are not one sigma long")
    beam = Beam(8.0, 4.0, 25.0)
    expected = island_fit.gaussian_axes(
        8.0 * island_fit.FWHM2CC, 4.0 * island_fit.FWHM2CC, 25.0
    )
    if not np.array_equal(island_fit.beam_axes(beam), expected):
        raise AssertionError("not the axes of the beam")


# beams that are not round: the FWHM of each axis in pixels, and the angle
LONG_BEAMS = [(6.0, 4.0, 0.0), (6.0, 4.0, 30.0), (7.0, 3.5, 120.0)]


def island_of_a_long_beam(a, b, pa, *sources):
    """
    The island of some sources with the shape of a beam that is not round, each
    (along the major axis, along the minor axis, peak) with the two offsets
    from the middle of the image in units of that axis, and where they are
    """
    shape = (81, 81)
    angle = np.radians(pa)
    major = a * np.array([np.cos(angle), np.sin(angle)])
    minor = b * np.array([-np.sin(angle), np.cos(angle)])
    image = np.zeros(shape)
    places = []
    for along, across, peak in sources:
        place = np.array([40.3, 39.8]) + along * major + across * minor
        image += gaussian(shape, *place, peak, a, b, pa)
        places.append(place)
    island = island_at(image, *np.round(places[0]).astype(int))
    island = dataclasses.replace(island, pixbeam=Beam(a, b, pa))
    return island, np.array(places) - (island.xmin, island.ymin)


@pytest.mark.parametrize("a, b, pa", LONG_BEAMS)
def test_mixture_of_two_in_a_beam_that_is_not_round(a, b, pa):
    """
    Two equal sources that are 0.8 of the beam apart, along its minor axis and
    along its major axis, are as far apart in units of the beam: both are found
    """
    for along, across in ((0.0, 0.4), (0.4, 0.0)):
        island, places = island_of_a_long_beam(
            a, b, pa, (-along, -across, 60.0), (along, across, 60.0)
        )
        if np.count_nonzero(island.curvature == -1) != 1:
            raise AssertionError("the blend has more than one maximum")
        found = island_fit.mixture(np.nan_to_num(island.data), 2, island.pixbeam)
        apart = np.hypot(*(np.array(found)[:, None, 1:3] - places).transpose(2, 0, 1))
        if not np.all(apart.min(axis=0) < 0.1 * b):
            raise AssertionError(f"components at {[c[1:3] for c in found]}: {places}")
        guesses = island_fit.guess_mixture(island, OPTIONS, Helper())
        if [g["components"].value for g in guesses][:2] != [1, 2]:
            raise AssertionError("no guess of two components for the blend")


@pytest.mark.parametrize("a, b, pa", [(BEAM, BEAM, 0.0), *LONG_BEAMS])
def test_guess_mixture_of_a_source_with_the_shape_of_the_beam(monkeypatch, a, b, pa):
    """
    It is no wider than the beam along any direction, so it gets one guess, and
    the mixtures of more components are not made: they take ten times as long
    """
    made = []
    mixture = island_fit.mixture

    def counting(weights, k, pixbeam):
        made.append(k)
        return mixture(weights, k, pixbeam)

    monkeypatch.setattr(island_fit, "mixture", counting)
    island, places = island_of_a_long_beam(a, b, pa, (0.0, 0.0, 30.0))
    guesses = island_fit.guess_mixture(island, OPTIONS, Helper())
    if made != [1] or len(guesses) != 1:
        raise AssertionError(f"mixtures of {made} components for one source")
    xo, yo = components(guesses[0])[0, 1:3]
    if np.hypot(xo - places[0, 0], yo - places[0, 1]) > 0.05:
        raise AssertionError(f"a component at ({xo}, {yo}): {places}")


def test_guess_mixture():
    # one guess for a source with the shape of the beam, at its centroid
    island, places = sources_of((0.3, -0.2, 50.0, 1))
    (params,) = island_fit.guess_mixture(island, OPTIONS, Helper())
    if not near(components(params), places, 0.02):
        raise AssertionError(f"a component at {components(params)[:, 1:3]}: {places}")

    # and one of each number of components for a blend
    half = 0.5 * BEAM
    island, places = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    guesses = island_fit.guess_mixture(island, OPTIONS, Helper())
    if [g["components"].value for g in guesses][:2] != [1, 2]:
        raise AssertionError(f"guesses of {[g['components'].value for g in guesses]}")
    if not near(components(guesses[1]), places, 0.2):
        raise AssertionError("the guess of two components is not at the sources")
    for guess in guesses:
        for name, parameter in guess.items():
            if parameter.vary and not parameter.min < parameter.value < parameter.max:
                raise AssertionError(f"{name} starts at a limit")

    # no more components than max_summits
    limited = dataclasses.replace(OPTIONS, max_summits=1)
    if len(island_fit.guess_mixture(island, limited, Helper())) != 1:
        raise AssertionError("more components than max_summits")
    # none for an island that does not reach the seed clip
    seedless = dataclasses.replace(OPTIONS, innerclip=100)
    if island_fit.guess_mixture(island, seedless, Helper()) != []:
        raise AssertionError("a guess for an island below the seed clip")
    # or that has no summit
    flat = dataclasses.replace(island, curvature=np.zeros_like(island.curvature))
    if island_fit.guess_mixture(flat, OPTIONS, Helper()) != []:
        raise AssertionError("a guess for an island without a summit")
    # or of a few pixels, which has one component with the shape of the beam
    small, _ = sources_of((0, 0, 8.0, 1), beam=2.5)
    if np.count_nonzero(np.isfinite(small.data)) > 6 or min(small.data.shape) < 3:
        raise AssertionError("the island is not a small one of three rows")
    if island_fit.guess_mixture(small, OPTIONS, Helper(2.5)) != []:
        raise AssertionError("a guess for an island of a few pixels")


def test_guess_mixture_of_a_negative_island():
    half = 0.5 * BEAM
    island, places = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    negative = dataclasses.replace(
        island, data=-island.data, curvature=-island.curvature
    )
    positive = island_fit.guess_mixture(island, OPTIONS, Helper())
    for guess, other in zip(
        island_fit.guess_mixture(negative, OPTIONS, Helper()), positive
    ):
        found, expected = components(guess), components(other)
        if not np.allclose(found[:, 0], -expected[:, 0]):
            raise AssertionError("the amplitudes are not negative")
        if not np.allclose(found[:, 1:], expected[:, 1:]):
            raise AssertionError("not the components of the positive island")
        amp = guess["c0_amp"]
        if not amp.min < amp.value < amp.max < 0:
            raise AssertionError("the limits of the amplitude are not negative")


##
# All the guesses of an island
##
def test_same_start():
    def model(*places):
        params = lmfit.Parameters()
        for i, (xo, yo) in enumerate(places):
            params.add(f"c{i}_xo", value=xo)
            params.add(f"c{i}_yo", value=yo)
        params.add("components", value=len(places))
        return params

    one = model((3, 4), (10, 12))
    if not island_fit.same_start(one, model((10.6, 12.6), (2.5, 4.5))):
        raise AssertionError("components within a pixel are not the same start")
    if island_fit.same_start(one, model((3, 4), (10, 13.5))):
        raise AssertionError("a component that is further is the same start")
    if island_fit.same_start(one, model((3, 4))):
        raise AssertionError("fewer components are the same start")
    if island_fit.same_start(one, model((3, 4), (3.2, 4.2))):
        raise AssertionError("two components at one of the other are the same start")


def test_island_guesses():
    """One guess for a point source, as they all start in the same place"""
    island, _ = sources_of((0.3, -0.2, 50.0, 1))
    (guess,) = island_fit.island_guesses(island, OPTIONS, Helper())
    (peaks,) = island_fit.guess_peaks(island, OPTIONS, Helper())
    if not np.array_equal(components(guess), components(peaks)):
        raise AssertionError("the guess of a point source is not that of the peaks")

    # in the order of the initialisers
    half = 0.5 * BEAM
    island, _ = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    numbers = [
        g["components"].value
        for g in island_fit.island_guesses(island, OPTIONS, Helper())
    ]
    if numbers[:2] != [1, 2]:
        raise AssertionError(f"guesses of {numbers} components")
    mixture = dataclasses.replace(OPTIONS, initialisers=("mixture", "peaks"))
    first = island_fit.island_guesses(island, mixture, Helper())[0]
    if first["c0_xo"].value == int(first["c0_xo"].value):
        raise AssertionError("the first guess is not that of the mixture")


def test_island_guesses_of_an_island_that_the_initialisers_have_no_guess_for():
    """It gets the guess of the peaks, so that no island is left out"""
    # one maximum, which is the guess of the peaks: nothing for the prominent
    point, _ = sources_of((0.3, -0.2, 50.0, 1))
    # a few pixels, which is too small for the mixture
    small, _ = sources_of((0, 0, 8.0, 1), beam=2.5)
    for island, name, helper in (
        (point, "prominent", Helper()),
        (small, "mixture", Helper(2.5)),
    ):
        options = dataclasses.replace(OPTIONS, initialisers=(name,))
        if island_fit.INITIALISERS[name](island, options, helper) != []:
            raise AssertionError(f"{name} has a guess for the island")
        (guess,) = island_fit.island_guesses(island, options, helper)
        (peaks,) = island_fit.guess_peaks(island, options, helper)
        if not np.array_equal(components(guess), components(peaks)):
            raise AssertionError(f"not the guess of the peaks, with {name} alone")
        model, _ = fitted(island, options)
        if model["components"].value != 1:
            raise AssertionError(f"the island is not fitted, with {name} alone")

    # the peaks are not added to the guesses of an initialiser that has some
    half = 0.5 * BEAM
    blend, _ = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    options = dataclasses.replace(OPTIONS, initialisers=("mixture",))
    guesses = island_fit.island_guesses(blend, options, Helper())
    if any(g["c0_xo"].value == int(g["c0_xo"].value) for g in guesses):
        raise AssertionError("the guess of the peaks, with the mixture alone")


def test_initialiser_names():
    # the one guess that an island always had, unless others are asked for
    if island_fit.DEFAULT_INITIALISERS != ("peaks",):
        raise AssertionError("the peaks are not the only default initialiser")
    if island_fit.initialiser_names(None) != island_fit.DEFAULT_INITIALISERS:
        raise AssertionError("not the default initialisers")
    if PEAKS.initialisers != island_fit.DEFAULT_INITIALISERS:
        raise AssertionError("the options do not have the default initialisers")
    if island_fit.initialiser_names(["mixture", "peaks"]) != ("mixture", "peaks"):
        raise AssertionError("not the initialisers that were given")
    if island_fit.initialiser_names("peaks") != ("peaks",):
        raise AssertionError("a name is not one initialiser")
    for names in ([], ["peaks", "summits"], "summits"):
        with pytest.raises(ValueError, match="mixture"):
            island_fit.initialiser_names(names)
        with pytest.raises(ValueError):
            island_fit.FitOptions(innerclip=5, outerclip=4, initialisers=names)
    # the options keep a name, or a list of names, as a tuple of them
    for names, kept in (("mixture", ("mixture",)), (["peaks", "mixture"], None)):
        options = island_fit.FitOptions(innerclip=5, outerclip=4, initialisers=names)
        if options.initialisers != (kept or tuple(names)):
            raise AssertionError(f"initialisers of {options.initialisers!r}")
        island, _ = sources_of((0.3, -0.2, 50.0, 1))
        if len(island_fit.island_guesses(island, options, Helper())) != 1:
            raise AssertionError(f"no guess with the initialisers {names!r}")


##
# The score of a fit
##
def test_pixels_per_element():
    """The sum of the square of the correlation of a pixel with every pixel"""
    for a, b in ((5.0, 5.0), (8.0, 4.0), (3.5, 3.5)):
        beam = Beam(a, b, 25.0)
        size = 61
        x, y = map(np.ravel, np.indices((size, size)))
        C = island_fit.Cmatrix(
            x,
            y,
            a * island_fit.FWHM2CC * island_fit.NOISE_CORRELATION,
            b * island_fit.FWHM2CC * island_fit.NOISE_CORRELATION,
            25.0,
        )
        middle = (size // 2) * size + size // 2
        if abs(island_fit.pixels_per_element(beam) - np.sum(C[middle] ** 2)) > 0.01:
            raise AssertionError(f"not the pixels of a beam of {a} by {b}")
    if island_fit.pixels_per_element(Beam(1.0, 1.0, 0.0)) != 1:
        raise AssertionError("less than a pixel to a measurement")


def test_model_score():
    beam = Beam(BEAM, BEAM, 0.0)
    per = island_fit.pixels_per_element(beam)
    residual = np.full(400, 2.0)
    # chi squared of 400 with a noise of 2, and 6 parameters
    cost = np.log(400 / per)
    found = island_fit.model_score(residual, 2.0, 6, beam)
    if found != pytest.approx(400 / per + 6 * cost):
        raise AssertionError(f"a score of {found}")
    if island_fit.parameter_cost(400, beam) != pytest.approx(cost):
        raise AssertionError("not the cost of a parameter")
    # a parameter costs 2 at least, however few the pixels are
    if island_fit.parameter_cost(10, beam) != 2:
        raise AssertionError("a parameter costs less than 2")

    # a residual counts for less where the source is bright
    flux = np.full(400, 2.0 / island_fit.MODEL_ERROR)
    found = island_fit.model_score(residual, 2.0, 0, beam, flux=flux)
    if found != pytest.approx(200 / per):
        raise AssertionError("the error of the model is not added to the noise")


##
# The choice between the fits
##
def test_fit_island_finds_a_blend_without_a_second_maximum():
    """A source of a third of the flux, one beam from another"""
    half = 0.5 * BEAM
    island, places = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1), seed=3)
    old, _ = fitted(island, PEAKS)
    if old["components"].value != 1:
        raise AssertionError("the peaks find the blend by themselves")
    new, is_flag = fitted(island)
    found = components(new)
    if not near(found, places, 0.2) or is_flag != 0:
        raise AssertionError(f"components at {found[:, 1:3]}: {places}")
    if not (abs(found[0, 0] - 60) < 6 and abs(found[1, 0] - 20) < 6):
        raise AssertionError(f"amplitudes of {found[:, 0]}")


def test_fit_island_does_not_split_a_wide_source():
    """One source of three beams, which the noise gives several maxima"""
    island, places = sources_of((0, 0, 15.0, 3), seed=14)
    old, _ = fitted(island, PEAKS)
    if old["components"].value < 2:
        raise AssertionError("the peaks do not split the source")
    new, is_flag = fitted(island)
    found = components(new)
    if not near(found, places, 0.5) or is_flag != 0:
        raise AssertionError(f"components at {found[:, 1:3]}: {places}")
    width = found[0, 3] * island_fit.CC2FHWM / BEAM
    if not 2.4 < width < 3.6:
        raise AssertionError(f"a source of {width} beams")


def test_fit_island_fits_a_point_source_once(monkeypatch):
    """Its guesses are one guess, so its fit is that of the peaks"""
    fits = []
    fit_pixels = island_fit.fit_pixels

    def counting(*args, **kwargs):
        fits.append((args[1]["components"].value, args[1]["c0_sx"].vary))
        return fit_pixels(*args, **kwargs)

    monkeypatch.setattr(island_fit, "fit_pixels", counting)
    island, _ = sources_of((0.3, -0.2, 30.0, 1), seed=5)
    new, _ = fitted(island)
    if fits != [(1, True)]:
        raise AssertionError(f"fits of {fits}: (components, with shapes)")
    old, _ = fitted(island, PEAKS)
    if not np.array_equal(components(new), components(old)):
        raise AssertionError("not the fit of the peaks")


def counted_fits(monkeypatch):
    """The (components, whether their shapes are fitted) of every fit from here on"""
    fits = []
    fit_pixels = island_fit.fit_pixels

    def counting(*args, **kwargs):
        params = args[1]
        fits.append((int(params["components"].value), bool(params["c0_sx"].vary)))
        return fit_pixels(*args, **kwargs)

    monkeypatch.setattr(island_fit, "fit_pixels", counting)
    return fits


def test_fit_island_does_not_fit_a_guess_that_can_not_be_better(monkeypatch):
    """
    Two sources that the peaks find. A third component would cost more than the
    whole score of the fit of two, so the guess of three is not fitted
    """
    fits = counted_fits(monkeypatch)
    island, places = sources_of((0, -4, 30.0, 1), (0, 4, 30.0, 1), seed=9)
    guesses = island_fit.island_guesses(island, OPTIONS, Helper())
    if sorted(g["components"].value for g in guesses) != [1, 2, 3]:
        raise AssertionError("not a guess of one, two and three components")
    new, _ = fitted(island)
    if (3, True) in fits or (2, True) not in fits:
        raise AssertionError(f"fits of {fits}: (components, with shapes)")
    if fits != sorted(fits, key=lambda fit: 6 * fit[0] if fit[1] else 3.5 * fit[0]):
        raise AssertionError(f"not in the order of the parameters: {fits}")
    if not near(components(new), places, 0.2):
        raise AssertionError(f"components at {components(new)[:, 1:3]}: {places}")


##
# Sources with the shape of the beam
##
def test_as_points():
    half = 0.5 * BEAM
    island, _ = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    guess = island_fit.guess_mixture(island, OPTIONS, Helper())[1]
    before = components(guess)
    points = island_fit.as_points(guess, island.pixbeam)
    sigma = BEAM * island_fit.FWHM2CC
    for number in range(2):
        prefix = f"c{number}_"
        for name, value in (("sx", sigma), ("sy", sigma), ("theta", 0.0)):
            parameter = points[prefix + name]
            if parameter.vary or parameter.value != pytest.approx(value):
                raise AssertionError(f"{name} of {parameter.value} is not the beam")
        if not int(points[prefix + "flags"].value) & island_fit.flags.FIXED2PSF:
            raise AssertionError("the component is not flagged as fixed to the psf")
        for name in ("amp", "xo", "yo"):
            if not points[prefix + name].vary:
                raise AssertionError(f"{name} is not fitted")
            if points[prefix + name].value != guess[prefix + name].value:
                raise AssertionError(f"{name} is not that of the guess")
    if island_fit.free_parameters(points) != 6:
        raise AssertionError("not three parameters for each point")
    # the guess is as it was
    if not np.array_equal(components(guess), before) or not guess["c0_sx"].vary:
        raise AssertionError("the guess was changed")
    if island_fit.free_parameters(guess) != 12:
        raise AssertionError("not six parameters for each component")
    # a guess whose shapes are not fitted is that model already
    if island_fit.as_points(points, island.pixbeam) is not None:
        raise AssertionError("points of a guess that has no shape to fit")


def test_island_candidates():
    half = 0.5 * BEAM
    island, _ = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1))
    one, two = island_fit.guess_mixture(island, OPTIONS, Helper())[:2]

    # one guess is fitted as it is
    (only,) = island_fit.island_candidates([two], island.pixbeam)
    if only.points or only.params is not two or only.counted != 12 or only.guess != 0:
        raise AssertionError("one guess is not the one model to fit")

    # more than one are each fitted as points too, the fewest parameters first
    candidates = island_fit.island_candidates([two, one], island.pixbeam)
    point = island_fit.POINT_PARAMETERS
    found = [(c.guess, c.points, c.counted) for c in candidates]
    expected = [(1, True, point), (1, False, 6), (0, True, 2 * point), (0, False, 12)]
    if found != expected:
        raise AssertionError(f"candidates of {found}")
    for candidate in candidates:
        fitted_shapes = candidate.params["c0_sx"].vary
        if fitted_shapes == candidate.points:
            raise AssertionError("the shapes of points are fitted, or of no other")
    if not 3 < point < 6:
        raise AssertionError("a point costs less than its fit, or as much as a shape")


def test_fit_island_finds_two_faint_sources_that_have_a_maximum_each(monkeypatch):
    """
    Two sources of 8 sigma that are 1.2 beams apart. One component with a shape
    lies over both and leaves less than the noise, for half the parameters of
    two components: counted so, the two are one. As points they are found, and
    they are measured with their shapes, as the peaks measure them
    """
    island, places = sources_of((0, -3, 8.0, 1), (0, 3, 8.0, 1), seed=3)
    if np.count_nonzero((island.curvature == -1) & np.isfinite(island.data)) != 2:
        raise AssertionError("the sources do not have a maximum each")
    new, is_flag = fitted(island)
    found = components(new)
    if not near(found, places, 0.3) or is_flag != 0:
        raise AssertionError(f"components at {found[:, 1:3]}: {places}")
    if not (new["c0_sx"].vary and new["c1_sx"].vary):
        raise AssertionError("the shapes of the sources were not fitted")
    old, _ = fitted(island, PEAKS)
    if not np.array_equal(found, components(old)):
        raise AssertionError("not the fit of the guess of the peaks")

    # a point that counts for as much as a component with a shape is no use
    monkeypatch.setattr(island_fit, "POINT_PARAMETERS", 6.0)
    one, _ = fitted(island)
    if one["components"].value != 1:
        raise AssertionError("two components, with points that cost as much as they")


def test_fit_island_does_not_split_a_faint_source_that_is_longer_than_the_beam(
    monkeypatch,
):
    """
    One source of 2 by 1 beams and 8 sigma, in noise that gives it two maxima.
    Two points are like it too, and count for a parameter more than the one
    component that it is. If they counted for the six that are fitted for
    them, the noise would decide, and here it decides for two
    """
    shape = (81, 81)
    image = noise(shape, 18) + gaussian(shape, 40.3, 39.8, 8.0, 2 * BEAM, BEAM, pa=30.0)
    island = island_at(image, 40, 40)
    old, _ = fitted(island, PEAKS)
    if old["components"].value != 2:
        raise AssertionError("the peaks do not split the source")
    new, is_flag = fitted(island)
    if new["components"].value != 1 or is_flag != 0:
        raise AssertionError(f"{new['components'].value} components for one source")
    size = np.sort(components(new)[0, 3:5]) * island_fit.CC2FHWM / BEAM
    if not (0.7 < size[0] < 1.3 and 1.6 < size[1] < 2.9):
        raise AssertionError(f"a source of {size} beams")

    monkeypatch.setattr(island_fit, "POINT_PARAMETERS", 3.0)
    split, _ = fitted(island)
    if split["components"].value != 2:
        raise AssertionError("one component, with points that cost what is fitted")


def test_fit_island_keeps_the_points_if_their_shapes_can_not_be_fitted(monkeypatch):
    """Then the points are what is measured, and they are flagged as such"""
    fit_pixels = island_fit.fit_pixels

    def failing(*args, **kwargs):
        params = args[1]
        if params["components"].value == 2 and params["c0_sx"].vary:
            raise island_fit.AegeanNaNModelError("no model")
        return fit_pixels(*args, **kwargs)

    monkeypatch.setattr(island_fit, "fit_pixels", failing)
    island, places = sources_of((0, -3, 8.0, 1), (0, 3, 8.0, 1), seed=3)
    model, _ = fitted(island)
    found = components(model)
    if not near(found, places, 0.3):
        raise AssertionError(f"components at {found[:, 1:3]}: {places}")
    for number in range(2):
        if model[f"c{number}_sx"].vary:
            raise AssertionError("the shape of a point was fitted")
        if not int(model[f"c{number}_flags"].value) & island_fit.flags.FIXED2PSF:
            raise AssertionError("a point is not flagged as fixed to the psf")


def test_fit_island_with_a_guess_fits_only_that_one(monkeypatch):
    half = 0.5 * BEAM
    island, _ = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1), seed=3)
    fits = []
    fit_pixels = island_fit.fit_pixels

    def counting(*args, **kwargs):
        fits.append(int(args[1]["components"].value))
        return fit_pixels(*args, **kwargs)

    monkeypatch.setattr(island_fit, "fit_pixels", counting)
    model, _ = fitted(island, guess=island_fit.guess_island)
    if fits != [1] or model["components"].value != 1:
        raise AssertionError(f"fits of {fits} components for one guess")


def test_fit_island_with_guesses_that_can_not_be_fitted():
    """Each has more parameters than the island has pixels: the first is kept"""
    island, _ = sources_of((0, 0, 5.5, 1))
    pixels = np.count_nonzero(np.isfinite(island.data))
    params = lmfit.Parameters()
    for i in range(pixels + 1):
        params.add(f"c{i}_amp", value=1.0)
    params.add("components", value=1, vary=False)
    kept = {}

    def convert(island, result, model, is_flag, options, wcshelper):
        kept.update(model=model, flags=is_flag, result=result)
        return []

    island_fit.fit_island(
        island, OPTIONS, Helper(), guess=lambda *args: params, convert=convert
    )
    if kept["model"] is not params or not kept["flags"] & island_fit.flags.NOTFIT:
        raise AssertionError("not the guess, flagged as not fitted")


def test_fit_island_makes_the_weights_of_the_pixels_once(monkeypatch):
    """They are the same for every guess of an island, and take as long as a fit"""
    made = []
    pixel_weights = island_fit.pixel_weights

    def counting(*args):
        made.append(args)
        return pixel_weights(*args)

    monkeypatch.setattr(island_fit, "pixel_weights", counting)
    half = 0.5 * BEAM
    island, places = sources_of((0, -half, 60.0, 1), (0, half, 20.0, 1), seed=3)
    model, _ = fitted(island)
    if len(made) != 1 or not near(components(model), places, 0.2):
        raise AssertionError(f"the weights were made {len(made)} times")
    # and not at all for a fit without the covariance
    fitted(island, dataclasses.replace(OPTIONS, docov=False))
    if len(made) != 1:
        raise AssertionError("weights for a fit without the covariance")
    # a fit of the pixels makes its own if it is given none
    params = island_fit.guess_island(island, OPTIONS, Helper())
    island_fit.fit_pixels(
        island.data, params, pixbeam=island.pixbeam, noise=1.0, docov=True
    )
    if len(made) != 2:
        raise AssertionError("a fit of the pixels without weights")
