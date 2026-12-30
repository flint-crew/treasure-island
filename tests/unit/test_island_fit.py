"""
Test _island_fit.py: the steps of the fit of an island.

The functions are checked against what was put into a simulated image, and with
maps and a beam that change over the image, so that a value that is taken from
the wrong place is seen. They are not compared with the source finder, which is
made of them: only its methods that call a function are compared with it.
"""

from __future__ import annotations

import copy
import dataclasses
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import NamedTuple

import lmfit
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter

import simulate
from AegeanTools import _island_fit as island_fit
from AegeanTools import flags
from AegeanTools import source_finder as sf
from AegeanTools.exceptions import AegeanNaNModelError
from AegeanTools.fitting import Cmatrix, elliptical_gaussian
from AegeanTools.models import ComponentSource, IslandSource
from AegeanTools.wcs_helpers import Beam

# the clips of the source finder, if none are given
INNERCLIP, OUTERCLIP = 5, 4
# the sources of the simulated image: an extended source in each of 3 x 3 places
SOURCES = 9
TRUTH = simulate.EXTENDED_TRUTH
# the true sigma of the sources along their minor and major axes, in pixels
SIGMA = (
    simulate.EXTENDED["b"] * island_fit.FWHM2CC,
    simulate.EXTENDED["a"] * island_fit.FWHM2CC,
)
# no measurement of the simulated sources should be this many of its
# uncertainties from the truth
PULL = 5
# how the source finder fits, if it is not told otherwise
OPTIONS = island_fit.FitOptions(innerclip=INNERCLIP, outerclip=OUTERCLIP)
MEASURED = dataclasses.replace(OPTIONS, doislandflux=True)


class Capturing(sf.SourceFinder):
    """Keeps the islands that it is given to fit, and does not fit them"""

    def __init__(self):
        super().__init__()
        self.islands = []

    def _fit_island(self, island_data):
        self.islands.append(island_data)
        return []


class Field(NamedTuple):
    """A simulated image that a source finder has loaded, and its islands"""

    sim: simulate.Simulation
    finder: sf.SourceFinder
    # the island of each simulated source, as the finder gives it to the fit,
    # in the order of the sources
    islands: list
    # the row and the column of each simulated source, zero based
    rows: np.ndarray
    cols: np.ndarray


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    """
    Nine sources, with a background and a noise map that change over the image:
    no two neighbouring pixels have the same value. The tests must not change it.
    """
    directory = tmp_path_factory.mktemp("island_fit")
    filename = str(directory / "simulated.fits")
    sim = simulate.simulate(noise="model", n=3, seed=7, filename=filename)
    rows, cols = np.indices(fits.getdata(filename).shape)
    maps = {
        "rmsin": 1.0 + 1e-4 * rows + 2e-4 * cols,
        "bkgin": 1e-4 * rows - 2e-4 * cols,
    }
    for name, data in maps.items():
        fits.writeto(str(directory / f"{name}.fits"), data, sim.header)
    finder = Capturing()
    finder.find_sources_in_image(
        filename,
        cores=1,
        progress=False,
        **{name: str(directory / f"{name}.fits") for name in maps},
    )
    # the island that each source is in. Noise can make other islands
    x, y = sim.pixels.T
    islands = []
    for row, col in zip(y, x):
        inside = [
            island
            for island in finder.islands
            if island.offsets[0] <= row < island.offsets[1]
            and island.offsets[2] <= col < island.offsets[3]
        ]
        if len(inside) != 1:
            raise AssertionError(f"{len(inside)} islands at row {row}, column {col}")
        islands += inside
    if len(islands) != SOURCES:
        raise AssertionError(f"{len(islands)} islands of sources")
    return Field(sim, finder, islands, y, x)


def make(field, island_data):
    finder = field.finder
    return island_fit.make_island(
        island_data, finder.img, finder.bkgimg, finder.rmsimg, finder.wcshelper
    )


def guess(field, island):
    return island_fit.guess_island(island, OPTIONS, field.finder.wcshelper)


def fitted(field, island, docov=True):
    return island_fit.fit_pixels(
        island.data,
        guess(field, island),
        pixbeam=island.pixbeam,
        noise=np.nanmax(island.rms),
        docov=docov,
    )


def components_of(field, island, fit, is_flag=0):
    return island_fit.to_components(
        result=fit.result,
        model=fit.model,
        isle_num=island.number,
        xmin=island.xmin,
        ymin=island.ymin,
        is_flag=is_flag,
        bkg=island.bkg,
        rms=island.rms,
        wcshelper=field.finder.wcshelper,
    )


def summits(data, curve, max_summits, wcshelper):
    """The initial guess of an island that is given as arrays, in noise of 1"""
    return island_fit.initial_parameters(
        data=data,
        rmsimg=np.ones_like(data),
        curve=curve,
        innerclip=INNERCLIP,
        outerclip=OUTERCLIP,
        origin=(0, 0),
        max_summits=max_summits,
        wcshelper=wcshelper,
    )


def check_pulls(sim, sources, columns=simulate.COLUMNS):
    """Every source is measured, and none is far from the truth"""
    for name, pulls in simulate.pulls(sim, sources, TRUTH, columns).items():
        if len(pulls) != len(sources):
            raise AssertionError(f"{len(pulls)} of {len(sources)} have an err_{name}")
        if np.abs(pulls).max() > PULL:
            raise AssertionError(
                f"{name} is {np.abs(pulls).max():.1f} uncertainties from the truth"
            )


def nearest_pixel(field, island, source):
    """
    The pixel of the box of an island that is nearest to a source, as indices of
    the box. None if the source is so near the border of two pixels that
    rounding decides.
    """
    ((col, row),) = simulate.pixel_positions(field.sim, [source])
    if min(abs(row % 1 - 0.5), abs(col % 1 - 0.5)) < 0.01:
        return None
    return (
        int(np.clip(np.rint(row), island.xmin, island.xmax - 1)) - island.xmin,
        int(np.clip(np.rint(col), island.ymin, island.ymax - 1)) - island.ymin,
    )


def extrema(image, xmin, xmax, ymin, ymax):
    """The curvature of a box of an image, from the neighbours of each pixel"""
    expected = np.zeros((xmax - xmin, ymax - ymin), dtype=np.int8)
    for x in range(xmin, xmax):
        for y in range(ymin, ymax):
            around = image[max(x - 1, 0) : x + 2, max(y - 1, 0) : y + 2]
            if image[x, y] == around.max():
                expected[x - xmin, y - ymin] = -1
            if image[x, y] == around.min():
                expected[x - xmin, y - ymin] = 1
    return expected


@pytest.mark.parametrize(
    "box",
    [
        # inside the image
        (3, 9, 4, 11),
        # up to the last row and the last column
        (5, 12, 6, 14),
        # from the first row
        (0, 6, 3, 9),
        # from the first column
        (3, 9, 0, 7),
        # from the first row and the first column
        (0, 5, 0, 6),
        # the whole image
        (0, 12, 0, 14),
    ],
)
def test_curvature_compares_with_the_pixels_around_the_box(box):
    image = np.random.default_rng(1).normal(size=(12, 14))
    curve = island_fit.curvature(image, *box)
    if curve.dtype != np.int8:
        raise AssertionError(f"the curvature is {curve.dtype}")
    if not np.array_equal(curve, extrema(image, *box)):
        raise AssertionError("the curvature is not that of the neighbours")
    # some pixel is only an extremum within the box, or this tests nothing
    if box != (0, 12, 0, 14):
        xmin, xmax, ymin, ymax = box
        alone = extrema(image[xmin:xmax, ymin:ymax], 0, xmax - xmin, 0, ymax - ymin)
        if np.array_equal(curve, alone):
            raise AssertionError("the pixels around the box make no difference")


def test_make_island(field):
    """An island has the pixels and the maps of its box"""
    finder = field.finder
    for island_data, row, col in zip(field.islands, field.rows, field.cols):
        island = make(field, island_data)
        xmin, xmax, ymin, ymax = island_data.offsets
        box = np.s_[xmin:xmax, ymin:ymax]
        if (island.xmin, island.xmax, island.ymin, island.ymax) != (
            xmin,
            xmax,
            ymin,
            ymax,
        ):
            raise AssertionError("the box is not that of the island")
        if island.number != island_data.isle_num or island.data is not island_data.i:
            raise AssertionError("the island is not the one that was given")
        for name, array in [("rms", finder.rmsimg), ("bkg", finder.bkgimg)]:
            if not np.array_equal(getattr(island, name), array[box]):
                raise AssertionError(f"{name} is not the map in the box of the island")
        if np.array_equal(island.rms, island.bkg):
            raise AssertionError("the maps are the same, so this tests nothing")
        # the source is the maximum of the island, and where it was put
        peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
        if island.curvature.shape != island.data.shape or island.curvature[peak] != -1:
            raise AssertionError("the peak of the island is not a maximum")
        if np.hypot(peak[0] + xmin - row, peak[1] + ymin - col) > 1.5:
            raise AssertionError("the peak of the island is not at its source")


def changing_beam(x, y):
    """A beam in pixels that is another one at every pixel"""
    return 6.0 + x / 1000, 5.0 - y / 1000, (x - y) / 100


def test_make_island_takes_the_beam_at_its_centre(field, monkeypatch):
    monkeypatch.setattr(field.finder.wcshelper, "get_psf_pix2pix", changing_beam)
    beams = set()
    for island_data in field.islands:
        island = make(field, island_data)
        xmin, xmax, ymin, ymax = island_data.offsets
        expected = changing_beam((xmin + xmax) / 2, (ymin + ymax) / 2)
        beam = (island.pixbeam.a, island.pixbeam.b, island.pixbeam.pa)
        if beam != expected:
            raise AssertionError(f"a beam of {beam} where it is {expected}")
        beams.add(beam)
    if len(beams) != SOURCES:
        raise AssertionError("the islands have the same beam, so this tests nothing")


def test_the_fields_of_an_island_can_not_be_set(field):
    island = make(field, field.islands[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        island.number = 2


def test_no_island_without_a_beam(field, monkeypatch):
    monkeypatch.setattr(
        field.finder.wcshelper,
        "get_psf_pix2pix",
        lambda x, y: (np.nan, np.nan, np.nan),
    )
    if make(field, field.islands[0]) is not None:
        raise AssertionError("an island was made where there is no beam")


def test_flood():
    """Islands are the pixels above the flood clip that join one above the seed clip"""
    data = np.zeros((9, 12))
    # an island with a pixel above the seed clip
    data[2:4, 2:5] = 4.5
    data[2, 3] = 6.0
    # one that only reaches the flood clip
    data[6:8, 8:10] = 4.5
    # a negative island
    data[6, 2:4] = -7.0
    found = list(island_fit.flood(data, np.ones_like(data), 5, 4))
    boxes = sorted(box[1:] for box in found)
    if boxes != [(2, 4, 2, 5), (6, 7, 2, 4)]:
        raise AssertionError(f"islands at {boxes}")
    for box, xmin, xmax, ymin, ymax in found:
        if not np.array_equal(box, data[xmin:xmax, ymin:ymax]):
            raise AssertionError("an island is not the pixels of its box")
    # with one clip, it is the seed and the flood
    if len(list(island_fit.flood(data, np.ones_like(data), 4))) != 3:
        raise AssertionError("a clip of 4 does not give three islands")
    if list(island_fit.flood(data, np.ones_like(data), 8)) != []:
        raise AssertionError("islands above a clip of 8")


def test_flood_blanks_what_is_not_of_the_island():
    data = np.zeros((6, 6))
    # two islands that are in each other's box, and are not joined
    data[0, 0:4] = data[0:4, 0] = 6.0
    data[2:4, 2:4] = 7.0
    for box, xmin, xmax, ymin, ymax in island_fit.flood(data, np.ones_like(data), 5, 4):
        kept = np.isfinite(box)
        if not np.all(box[kept] == box[kept][0]):
            raise AssertionError("an island has the pixels of another island")
        if np.any(data[xmin:xmax, ymin:ymax][kept] < 4):
            raise AssertionError("an island has pixels below the flood clip")


def test_initial_parameters(field, monkeypatch):
    """
    One component for each simulated source: at its brightest pixel, with the
    shape of the beam there, and within the limits that the beam and the noise
    give
    """
    monkeypatch.setattr(field.finder.wcshelper, "get_psf_pix2pix", changing_beam)
    for island_data, row, col in zip(field.islands, field.rows, field.cols):
        island = make(field, island_data)
        params = guess(field, island)
        if params["components"].value != 1:
            raise AssertionError(f"{params['components'].value} components")
        peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
        amp = island.data[peak]
        xo, yo = params["c0_xo"], params["c0_yo"]
        if (xo.value, yo.value) != peak or params["c0_amp"].value != amp:
            raise AssertionError("the component does not start at the brightest pixel")
        if np.hypot(xo.value + island.xmin - row, yo.value + island.ymin - col) > 1.5:
            raise AssertionError("the component does not start at its source")

        # The beam is that of the summit. It is asked for with the row and the
        # column within the box swapped, which this allows for
        a, b, pa = changing_beam(peak[0] + island.xmin, peak[1] + island.ymin)
        size = max(island.data.shape) / 1000
        sy = params["c0_sy"].value
        if abs(sy - b * island_fit.FWHM2CC) > size:
            raise AssertionError(f"sy starts at {sy}, for a beam of {b} pixels")
        if abs(params["c0_theta"].value - pa) > 10 * size:
            raise AssertionError("the angle does not start at that of the beam")
        # the major axis starts 1% above the minor one, or at that of the beam
        sx = params["c0_sx"].value
        if not np.isclose(sx, max(a * island_fit.FWHM2CC, 1.01 * sy), atol=size):
            raise AssertionError(f"sx starts at {sx}, for a beam of {a} pixels")

        # the position may move by half the diagonal of the beam
        reach = 0.5 * np.hypot(a, b)
        for position in (xo, yo):
            limits = (position.value - position.min, position.max - position.value)
            if not np.allclose(limits, reach, atol=size):
                raise AssertionError(f"the position may move by {limits}: {reach}")
        # the peak may be higher by what a source loses at the corner of a
        # pixel, which is more than 5% for this beam, and by the seed clip
        # times the noise
        noise = island.rms[peak]
        above = island_fit.pixel_loss(Beam(a, b, pa))
        if not 1.05 < above < 1.07:
            raise AssertionError(f"a source at the corner of a pixel loses {above}")
        limit = above * amp + INNERCLIP * noise
        # to a part in a thousand, as the beam is not quite the one of this pixel
        if not np.isclose(params["c0_amp"].max, limit, rtol=1e-3):
            raise AssertionError("the limit of the peak is not from the noise there")
        if np.isclose(params["c0_amp"].max, limit - noise, rtol=1e-3):
            raise AssertionError("the noise of another pixel would do as well")
        if not all(params[f"c0_{name}"].vary for name in ("amp", "xo", "sx", "theta")):
            raise AssertionError("a parameter of the component is not fitted")


def test_estimate_lmfit_parinfo_is_initial_parameters(field):
    """The method of the source finder gives the model of the function"""
    island = make(field, field.islands[0])
    model = field.finder.estimate_lmfit_parinfo(
        island.data,
        island.rms,
        island.curvature,
        INNERCLIP,
        OUTERCLIP,
        offsets=[island.xmin, island.ymin],
        max_summits=None,
    )
    if model != guess(field, island):
        raise AssertionError("estimate_lmfit_parinfo gives another model")


def test_initial_parameters_of_many_components(field):
    """max_summits limits the components that are fitted, not those that are found"""
    data = np.full((9, 20), 5.0)
    data[4, 4], data[4, 10], data[4, 16] = 30.0, 20.0, 10.0
    curve = island_fit.curvature(data, 0, 9, 0, 20)
    wcshelper = field.finder.wcshelper
    params = summits(data, curve, None, wcshelper)
    if params["components"].value != 3:
        raise AssertionError(f"{params['components'].value} components")
    # the brightest first
    if [params[f"c{i}_amp"].value for i in range(3)] != [30.0, 20.0, 10.0]:
        raise AssertionError("the components are not in order of their peaks")
    limited = summits(data, curve, 2, wcshelper)
    if [limited[f"c{i}_amp"].vary for i in range(3)] != [True, True, False]:
        raise AssertionError("max_summits does not fix the third component")
    if not int(limited["c2_flags"].value) & flags.NOTFIT:
        raise AssertionError("the component that is not fitted is not flagged")


def test_a_summit_below_the_seed_clip_is_no_component(field):
    data = np.full((9, 14), 4.5)
    # one summit above the seed clip, and one between the flood and the seed clip
    data[4, 4], data[4, 10] = 30.0, 4.9
    curve = island_fit.curvature(data, 0, 9, 0, 14)
    params = summits(data, curve, None, field.finder.wcshelper)
    if params["components"].value != 1 or params["c0_amp"].value != 30.0:
        raise AssertionError(f"{params['components'].value} components")


def test_no_initial_parameters_without_a_summit(field):
    """A flat island has no maximum, so there is nothing to fit"""
    data = np.full((5, 5), 6.0)
    curve = np.zeros((5, 5), dtype=np.int8)
    params = summits(data, curve, None, field.finder.wcshelper)
    if params is not None:
        raise AssertionError("a model for an island without a summit")


def test_fit_pixels(field):
    """The fit finds the peak, the position and the size that were put in"""
    for island_data, row, col in zip(field.islands, field.rows, field.cols):
        island = make(field, island_data)
        fit = fitted(field, island)
        if not (fit.result.success and fit.result.errorbars):
            raise AssertionError("the fit failed")
        model = fit.model
        sizes = sorted([model["c0_sx"], model["c0_sy"]], key=lambda p: p.value)
        for what, parameter, truth in [
            ("peak", model["c0_amp"], TRUTH["peak_flux"]),
            ("row", model["c0_xo"], row - island.xmin),
            ("column", model["c0_yo"], col - island.ymin),
            ("minor axis", sizes[0], SIGMA[0]),
            ("major axis", sizes[1], SIGMA[1]),
        ]:
            if not abs(parameter.value - truth) < PULL * parameter.stderr:
                raise AssertionError(
                    f"the {what} is {parameter.value} +- {parameter.stderr}: {truth}"
                )


def test_fit_pixels_without_the_covariance(field):
    """
    The fit finds what was put in. Its uncertainties are too small in this noise,
    which is correlated, so the measurements are compared with the truth itself
    """
    for island_data, row, col in zip(field.islands, field.rows, field.cols):
        island = make(field, island_data)
        fit = fitted(field, island, docov=False)
        if not (fit.result.success and fit.result.errorbars):
            raise AssertionError("the fit failed")
        model = fit.model
        sizes = sorted([model["c0_sx"].value, model["c0_sy"].value])
        if not np.isclose(model["c0_amp"].value, TRUTH["peak_flux"], rtol=0.05):
            raise AssertionError(f"a peak of {model['c0_amp'].value}")
        if not np.allclose(sizes, SIGMA, rtol=0.05):
            raise AssertionError(f"axes of {sizes} pixels: {SIGMA}")
        offset = np.hypot(
            model["c0_xo"].value + island.xmin - row,
            model["c0_yo"].value + island.ymin - col,
        )
        if offset > 0.2:
            raise AssertionError(f"{offset:.2f} pixels from where the source is")


def test_fit_pixels_with_and_without_the_covariance(field):
    """The correlation of the noise changes the fit and its uncertainties"""
    island = make(field, field.islands[0])
    with_cov, without = fitted(field, island, True), fitted(field, island, False)
    for name in ("c0_amp", "c0_xo", "c0_sx"):
        a, b = with_cov.model[name], without.model[name]
        if a.value == b.value or a.stderr <= b.stderr:
            raise AssertionError(
                f"{name}: {a.value} +- {a.stderr} with the covariance, "
                f"{b.value} +- {b.stderr} without"
            )


def test_fit_pixels_scales_the_uncertainties_with_the_noise(field):
    island = make(field, field.islands[0])
    once, thrice = (
        island_fit.fit_pixels(
            island.data,
            guess(field, island),
            pixbeam=island.pixbeam,
            noise=noise,
            docov=True,
        ).model
        for noise in (1.0, 3.0)
    )
    for name in ("c0_amp", "c0_xo", "c0_sx"):
        if once[name].value != thrice[name].value:
            raise AssertionError(f"{name} depends on the noise that is given")
        if not np.isclose(thrice[name].stderr, 3 * once[name].stderr):
            raise AssertionError(f"the uncertainty of {name} is not 3 times larger")


def island_in_correlated_noise(beam, seed, white=0.0):
    """
    The pixels of an extended source that are above 5 sigma, in noise of rms 1
    that is correlated as the fit takes it to be for a beam of this many pixels,
    and the parameters to start its fit from. A part of the variance of the
    noise can be white instead, which is not correlated at all.
    """
    size = int(8 * beam)
    rng = np.random.default_rng(seed)
    # white noise that is smoothed is correlated as a gaussian sqrt(2) wider
    smoothing = beam * island_fit.FWHM2CC / 2
    noise = gaussian_filter(rng.normal(size=(size, size)), smoothing, mode="wrap")
    noise /= noise.std()
    noise = np.sqrt(1 - white) * noise + np.sqrt(white) * rng.normal(size=(size, size))
    truth = dict(
        amp=60.0,
        xo=size / 2 + 0.3,
        yo=size / 2 - 0.2,
        sx=2 * beam * island_fit.FWHM2CC,
        sy=1.2 * beam * island_fit.FWHM2CC,
        theta=20.0,
    )
    x, y = np.indices((size, size))
    data = noise + elliptical_gaussian(x, y, *truth.values())
    data[data < 5] = np.nan
    params = lmfit.Parameters()
    params.add("c0_amp", value=np.nanmax(data), min=30, max=120)
    params.add("c0_xo", value=size / 2, min=size / 2 - 3, max=size / 2 + 3)
    params.add("c0_yo", value=size / 2, min=size / 2 - 3, max=size / 2 + 3)
    params.add(
        "c0_sx", value=1.1 * truth["sx"], min=0.5 * truth["sx"], max=2 * truth["sx"]
    )
    params.add(
        "c0_sy", value=0.9 * truth["sy"], min=0.5 * truth["sy"], max=2 * truth["sy"]
    )
    params.add("c0_theta", value=15.0)
    params.add("c0_flags", value=0, vary=False)
    params.add("components", value=1, vary=False)
    return data, params, truth


@pytest.mark.parametrize("beam", [5, 12])
def test_fit_pixels_of_a_well_sampled_image(beam):
    """
    The fit has uncertainties, and they are right, however many pixels there
    are across the beam. With 12 pixels, nearly half of the sources had no
    uncertainties, and the others had uncertainties that were far too small.
    """
    pulls = []
    for seed in range(6):
        data, params, truth = island_in_correlated_noise(beam, seed)
        model = island_fit.fit_pixels(
            data, params, pixbeam=Beam(beam, beam, 0.0), noise=1.0, docov=True
        ).model
        for name, true in truth.items():
            parameter = model["c0_" + name]
            if not (parameter.stderr is not None and parameter.stderr > 0):
                raise AssertionError(
                    f"seed {seed}: the uncertainty of {name} is {parameter.stderr}"
                )
            pulls.append((parameter.value - true) / parameter.stderr)
    # 36 measurements: none is far from the truth, and their scatter is that of
    # their uncertainties
    if np.max(np.abs(pulls)) > PULL:
        raise AssertionError(f"a measurement is {np.max(np.abs(pulls)):.1f} sigma off")
    if not 0.6 < np.std(pulls) < 1.5:
        raise AssertionError(f"the measurements scatter by {np.std(pulls):.2f} sigma")


@pytest.mark.parametrize("beam", [5, 8])
def test_fit_pixels_in_noise_that_is_partly_white(beam):
    """
    A twentieth of the variance of the noise is not correlated between pixels,
    which the fit does not expect, and its measurements and uncertainties are
    still right. Without the floor in the correlation they were not: the
    measurements scattered by 6 times their uncertainties with a beam of 5
    pixels, and by 200 times with a beam of 8.
    """
    pulls = []
    for seed in range(6):
        data, params, truth = island_in_correlated_noise(beam, seed, white=0.05)
        model = island_fit.fit_pixels(
            data, params, pixbeam=Beam(beam, beam, 0.0), noise=1.0, docov=True
        ).model
        pulls += [
            (model["c0_" + name].value - true) / model["c0_" + name].stderr
            for name, true in truth.items()
        ]
    if np.max(np.abs(pulls)) > PULL:
        raise AssertionError(f"a measurement is {np.max(np.abs(pulls)):.1f} sigma off")
    if not 0.6 < np.std(pulls) < 1.5:
        raise AssertionError(f"the measurements scatter by {np.std(pulls):.2f} sigma")


@pytest.mark.parametrize("beam", [3.5, 5, 12])
def test_noise_correlation(beam):
    """
    The correlation of the noise between the pixels of an island: that of
    fitting.Cmatrix with a floor, which limits how small its eigenvalues are,
    and so how much weight the fit can give to a pattern of pixels
    """
    data, _, _ = island_in_correlated_noise(beam, seed=0)
    pixbeam = Beam(beam, 0.8 * beam, 30.0)
    C = island_fit.noise_correlation(data, pixbeam)
    pixels = int(np.isfinite(data).sum())
    if C.shape != (pixels, pixels):
        raise AssertionError(f"{C.shape} for {pixels} pixels")
    if not np.array_equal(np.diag(C), np.ones(pixels)):
        raise AssertionError("a pixel is not correlated with itself by 1")
    if not np.allclose(C, C.T, rtol=0, atol=1e-12):
        raise AssertionError("the correlation is not symmetric")
    # the pixels are in the order of numpy.where, and blank pixels are left out
    rows, cols = np.where(np.isfinite(data))
    scale = island_fit.FWHM2CC * island_fit.NOISE_CORRELATION
    gaussian = Cmatrix(rows, cols, pixbeam.a * scale, pixbeam.b * scale, pixbeam.pa)
    floor = island_fit.NOISE_FLOOR
    if not np.allclose(C, (1 - floor) * gaussian + floor * np.eye(pixels)):
        raise AssertionError("the correlation is not a gaussian with a floor")
    # without the floor the smallest eigenvalue is far below it for a beam of
    # many pixels, and with it none is
    smallest = np.linalg.eigvalsh(C)[0]
    if not smallest > 0.99 * floor:
        raise AssertionError(f"the smallest eigenvalue is {smallest}")
    if beam >= 12 and not np.linalg.eigvalsh(gaussian)[0] < 1e-6 * floor:
        raise AssertionError("the matrix is not singular without a floor either")


def test_to_components(field):
    """The components are the sources that were put in, where they were put"""
    components = []
    for island_data in field.islands:
        island = make(field, island_data)
        (component,) = components_of(field, island, fitted(field, island))
        if type(component) is not ComponentSource:
            raise AssertionError(f"a {type(component)}")
        if (component.island, component.source) != (island.number, 0):
            raise AssertionError("the component is not numbered after its island")
        if component.flags != 0:
            raise AssertionError(f"flags {component.flags}")
        if not component.a >= component.b or not -90 < component.pa <= 90:
            raise AssertionError("a < b, or an angle outside (-90, 90]")
        components.append(component)
    _, distances = simulate.nearest(field.sim, components)
    if distances.max() > 0.5:
        raise AssertionError(f"a component is {distances.max():.2f} pixels away")
    check_pulls(field.sim, components)


def test_to_components_reads_the_maps_at_the_component(field):
    checked = 0
    for island_data in field.islands:
        island = make(field, island_data)
        (component,) = components_of(field, island, fitted(field, island))
        pixel = nearest_pixel(field, island, component)
        if pixel is None:
            continue
        checked += 1
        if component.local_rms != island.rms[pixel]:
            raise AssertionError("local_rms is not the noise at the component")
        if component.background != island.bkg[pixel]:
            raise AssertionError("background is not the background at the component")
    if checked < SOURCES - 2:
        raise AssertionError(f"only {checked} components were checked")


def test_to_components_on_a_blank_pixel(field):
    """Where the maps are blank at the component, the nearest pixel that is not"""
    island = make(field, field.islands[0])
    fit = fitted(field, island)
    (before,) = components_of(field, island, fit)
    pixel = nearest_pixel(field, island, before)
    rms = island.rms.copy()
    rms[pixel[0] - 1 : pixel[0] + 2, pixel[1] - 1 : pixel[1] + 2] = np.nan
    (after,) = components_of(field, dataclasses.replace(island, rms=rms), fit)
    filled = np.argwhere(np.isfinite(rms))
    distance = np.hypot(
        filled[:, 0] + island.xmin - field.rows[0],
        filled[:, 1] + island.ymin - field.cols[0],
    )
    # the pixels that are about as near as the nearest one, which is 2 away
    near = [tuple(p) for p in filled[distance < 2.5]]
    if not np.isfinite(after.local_rms) or after.local_rms == before.local_rms:
        raise AssertionError(f"a noise of {after.local_rms} on a blank pixel")
    if not any(
        after.local_rms == rms[p] and after.background == island.bkg[p] for p in near
    ):
        raise AssertionError("the noise is not that of a pixel next to the blank ones")


def test_to_components_adds_the_flags_that_are_given(field):
    island = make(field, field.islands[0])
    (component,) = components_of(field, island, fitted(field, island), flags.FITERR)
    if not component.flags & flags.FITERR:
        raise AssertionError("the flag is not on the component")
    if component.err_peak_flux != -1:
        raise AssertionError("an uncertainty for a component that is flagged FITERR")


def test_to_components_does_not_change_the_fit(field):
    """A fit can be converted more than once"""
    island = make(field, field.islands[0])
    fit = fitted(field, island)
    before = copy.deepcopy(fit.model)
    (first,) = components_of(field, island, fit)
    (second,) = components_of(field, island, fit)
    for name in before:
        if fit.model[name].value != before[name].value:
            raise AssertionError(f"{name} of the model was changed")
        if fit.model[name].max != before[name].max:
            raise AssertionError(f"the limit of {name} of the model was changed")
    for name in first.names:
        if name != "uuid" and getattr(first, name) != getattr(second, name):
            raise AssertionError(f"{name} is another one the second time")


def test_result_to_components_is_the_functions(field):
    """The method of the source finder gives the sources of the functions"""
    island_data = copy.copy(field.islands[0])
    island_data.doislandflux = True
    island = make(field, island_data)
    fit = fitted(field, island)
    wcshelper = field.finder.wcshelper
    expected = island_fit.island_sources(
        island, fit.result, fit.model, 0, MEASURED, wcshelper
    )
    sources = field.finder.result_to_components(fit.result, fit.model, island_data, 0)
    if [type(s) for s in sources] != [ComponentSource, IslandSource]:
        raise AssertionError("not one component and its island")
    for source, other in zip(sources, expected):
        for name in source.names:
            a, b = getattr(source, name), getattr(other, name)
            # the uncertainty of the flux of an island is not known, and is blank
            if name != "uuid" and a != b and not (np.isnan(a) and np.isnan(b)):
                raise AssertionError(f"{name} is not that of the functions")


def test_to_island_source(field):
    """An island is measured from its pixels, and where its brightest one is"""
    islands = []
    for island_data in field.islands:
        island = make(field, island_data)
        offsets = (island.xmin, island.xmax, island.ymin, island.ymax)
        measured = island_fit.to_island_source(
            idata=island.data,
            isle_num=island.number,
            components=3,
            box=offsets,
            outerclip=OUTERCLIP,
            bkg=island.bkg,
            rms=island.rms,
            wcshelper=field.finder.wcshelper,
        )
        if type(measured) is not IslandSource:
            raise AssertionError(f"a {type(measured)}")
        if (measured.island, measured.components) != (island.number, 3):
            raise AssertionError("not the number and the components that were given")
        peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
        if measured.peak_flux != island.data[peak]:
            raise AssertionError("the peak is not the brightest pixel")
        if measured.local_rms != island.rms[peak]:
            raise AssertionError("local_rms is not the noise at the brightest pixel")
        if measured.background != island.bkg[peak]:
            raise AssertionError("background is not that at the brightest pixel")
        if measured.pixels != np.isfinite(island.data).sum():
            raise AssertionError("not the number of pixels of the island")
        if measured.extent != list(offsets):
            raise AssertionError("not the box of the island")
        # Most of the flux of the source is above the flood clip, and none of it
        # is counted twice
        fraction = measured.int_flux / TRUTH["int_flux"]
        if not 0.85 < fraction < 1.05:
            raise AssertionError(f"{fraction:.2f} of the flux of the source")
        # in arcsec: across the island, which is wider than the source
        size = 3600 * measured.max_angular_size
        if not TRUTH["a"] < size < 4 * TRUTH["a"]:
            raise AssertionError(f"an island of {size:.0f} arcsec")
        islands.append(measured)
    # at the brightest pixel, which the noise moves by a pixel or two
    _, distances = simulate.nearest(field.sim, islands)
    if distances.max() > 3:
        raise AssertionError(f"an island is {distances.max():.2f} pixels away")


def test_blank_island(field):
    """Only the pixels of the island are blanked, and all of them"""
    island = make(field, field.islands[0])
    image = field.finder.img.copy()
    island_fit.blank_island(
        image=image,
        idata=island.data,
        rms=island.rms,
        outerclip=OUTERCLIP,
        xmin=island.xmin,
        ymin=island.ymin,
    )
    blanked = np.isnan(image) & np.isfinite(field.finder.img)
    expected = np.zeros_like(blanked)
    expected[island.xmin : island.xmax, island.ymin : island.ymax] = np.isfinite(
        island.data
    )
    if not np.array_equal(blanked, expected):
        raise AssertionError("the blanked pixels are not those of the island")


def test_the_limits_of_shape_and_angle():
    component = ComponentSource()
    component.a, component.b, component.pa = 2.0, 5.0, 10.0
    component.err_a, component.err_b = 0.2, 0.5
    island_fit.fix_shape(component)
    if (component.a, component.b, component.pa) != (5.0, 2.0, 100.0):
        raise AssertionError("the axes are not swapped")
    if (component.err_a, component.err_b) != (0.5, 0.2):
        raise AssertionError("the uncertainties of the axes are not swapped")
    if [island_fit.pa_limit(pa) for pa in (100.0, -90.0, 90.0, 0.0)] != [
        -80.0,
        90.0,
        90.0,
        0.0,
    ]:
        raise AssertionError("the position angle is not in (-90, 90]")


def test_fit_island(field):
    """The whole chain finds the sources that were put in"""
    wcshelper = field.finder.wcshelper
    components = []
    for island_data in field.islands:
        island = make(field, island_data)
        sources = island_fit.fit_island(island, MEASURED, wcshelper)
        if [type(s) for s in sources] != [ComponentSource, IslandSource]:
            raise AssertionError("not one component and its island")
        component, measured = sources
        if component.flags != 0 or component.island != island.number:
            raise AssertionError("the component is flagged, or of another island")
        if (measured.island, measured.components) != (island.number, 1):
            raise AssertionError("the island does not have its one component")
        components.append(component)
        # the island is only measured if that is asked for
        if len(island_fit.fit_island(island, OPTIONS, wcshelper)) != 1:
            raise AssertionError("an island that was not asked for")
    check_pulls(field.sim, components)


def test_fit_island_takes_the_noise_of_the_island_as_its_largest(field):
    """The uncertainties are those for the greatest noise in the box"""
    island = make(field, field.islands[0])
    wcshelper = field.finder.wcshelper
    (before,) = island_fit.fit_island(island, OPTIONS, wcshelper)
    # a corner of the box, which is not a pixel of the island
    corner = (0, 0)
    if np.isfinite(island.data[corner]):
        raise AssertionError("the corner is a pixel of the island")
    rms = island.rms.copy()
    rms[corner] = 3 * np.nanmax(island.rms)
    (after,) = island_fit.fit_island(
        dataclasses.replace(island, rms=rms), OPTIONS, wcshelper
    )
    if after.peak_flux != before.peak_flux:
        raise AssertionError("the fit depends on the noise outside of the island")
    if not np.isclose(after.err_peak_flux, 3 * before.err_peak_flux):
        raise AssertionError(
            f"err_peak_flux is {after.err_peak_flux / before.err_peak_flux:.2f} "
            "times larger for a noise that is 3 times larger"
        )


def test_fit_island_fits_as_the_options_say(field):
    island = make(field, field.islands[0])
    wcshelper = field.finder.wcshelper
    (default,) = island_fit.fit_island(island, OPTIONS, wcshelper)

    # without the correlation of the noise the uncertainties are smaller
    nocov = dataclasses.replace(OPTIONS, docov=False)
    (component,) = island_fit.fit_island(island, nocov, wcshelper)
    if not 0 < component.err_peak_flux < default.err_peak_flux:
        raise AssertionError(
            f"err_peak_flux is {component.err_peak_flux} without the covariance, "
            f"and {default.err_peak_flux} with it"
        )

    # a component beyond max_summits is not fitted
    none = dataclasses.replace(OPTIONS, max_summits=0)
    (component,) = island_fit.fit_island(island, none, wcshelper)
    if not component.flags & flags.NOTFIT or component.peak_flux == default.peak_flux:
        raise AssertionError("a component was fitted with max_summits of 0")

    # a higher seed clip than the peak of the island leaves nothing to fit
    high = dataclasses.replace(OPTIONS, innerclip=2 * TRUTH["peak_flux"])
    if island_fit.fit_island(island, high, wcshelper) != []:
        raise AssertionError("sources of an island that is below the seed clip")


def test_fit_island_takes_its_steps_as_arguments(field):
    """The initial guess and the conversion are the functions that are given"""
    island = make(field, field.islands[0])
    wcshelper = field.finder.wcshelper
    (expected,) = island_fit.fit_island(island, OPTIONS, wcshelper)
    seen = []

    def guess(island, options, wcshelper):
        seen.append("guess")
        return island_fit.guess_island(island, options, wcshelper)

    def convert(island, result, model, is_flag, options, wcshelper):
        seen.append("convert")
        sources = island_fit.island_sources(
            island, result, model, is_flag, options, wcshelper
        )
        for source in sources:
            source.flags |= flags.WCSERR
        return sources

    (source,) = island_fit.fit_island(
        island, OPTIONS, wcshelper, guess=guess, convert=convert
    )
    if seen != ["guess", "convert"]:
        raise AssertionError(f"the steps that were called: {seen}")
    if source.peak_flux != expected.peak_flux or not source.flags & flags.WCSERR:
        raise AssertionError("not the sources of the conversion that was given")

    # without a model there is nothing to fit, and nothing to convert
    sources = island_fit.fit_island(
        island,
        OPTIONS,
        wcshelper,
        guess=lambda island, options, wcs: None,
        convert=convert,
    )
    if sources != [] or seen != ["guess", "convert"]:
        raise AssertionError("sources, or a conversion, without an initial guess")


def test_fit_island_without_a_summit(field):
    """An island in which no component is found gives no sources"""
    island = make(field, field.islands[0])
    flat = dataclasses.replace(island, curvature=np.zeros_like(island.curvature))
    if island_fit.fit_island(flat, MEASURED, field.finder.wcshelper) != []:
        raise AssertionError("sources for an island without a summit")


def row_of(island, pixels):
    """An island that is only the brightest pixel and its neighbours in its row"""
    peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
    data = np.full_like(island.data, np.nan)
    columns = slice(peak[1] - pixels // 2, peak[1] - pixels // 2 + pixels)
    data[peak[0], columns] = island.data[peak[0], columns]
    return dataclasses.replace(island, data=data)


@pytest.mark.parametrize(
    "pixels, expected",
    [
        # too few pixels for the shape, which is then that of the beam. A row
        # of pixels does not give the uncertainties
        (5, flags.FIXED2PSF | flags.FITERR),
        (3, flags.FIXED2PSF | flags.FITERR | flags.FITERRSMALL),
        # and too few for the peak and the position
        (2, flags.FIXED2PSF | flags.FITERRSMALL | flags.NOTFIT),
    ],
)
def test_fit_island_with_few_pixels(field, pixels, expected):
    """A small island gets the shape of the beam, and flags that say so"""
    island = row_of(make(field, field.islands[0]), pixels)
    (component,) = island_fit.fit_island(island, OPTIONS, field.finder.wcshelper)
    if component.flags != expected:
        raise AssertionError(f"flags {component.flags} for {pixels} pixels")
    # the major axis starts 1% above the minor one, and stays there
    if not np.allclose(
        (component.a, component.b), (component.psf_a, component.psf_b), rtol=0.011
    ):
        raise AssertionError(
            f"a shape of {component.a} x {component.b} for a beam of "
            f"{component.psf_a} x {component.psf_b}"
        )
    # the uncertainties are not known
    if component.err_peak_flux != -1 or component.err_ra != -1:
        raise AssertionError("an uncertainty for a fit that has none")
    if expected & flags.NOTFIT and component.peak_flux != np.nanmax(island.data):
        raise AssertionError("the peak is not the brightest pixel, so it was fitted")


def test_island_sources(field):
    """The conversion that fit_island uses if none is given"""
    island = make(field, field.islands[0])
    fit = fitted(field, island)
    wcshelper = field.finder.wcshelper
    (component,) = island_fit.island_sources(
        island, fit.result, fit.model, 0, OPTIONS, wcshelper
    )
    if type(component) is not ComponentSource:
        raise AssertionError(f"a {type(component)} for an island that is not measured")
    sources = island_fit.island_sources(
        island, fit.result, fit.model, 0, MEASURED, wcshelper
    )
    if [type(s) for s in sources] != [ComponentSource, IslandSource]:
        raise AssertionError("not one component and its island")
    if sources[1].components != 1 or sources[0].island != island.number:
        raise AssertionError("the island does not have its component")


def test_the_options_that_are_not_given():
    """Only the clips have to be given: the rest is as the source finder has it"""
    expected = island_fit.FitOptions(
        innerclip=INNERCLIP,
        outerclip=OUTERCLIP,
        max_summits=None,
        docov=True,
        dobias=False,
        doislandflux=False,
    )
    if OPTIONS != expected:
        raise AssertionError(f"{OPTIONS}")
    with pytest.raises(dataclasses.FrozenInstanceError):
        OPTIONS.docov = False


def test_the_source_finder_fits_with_its_options(field, monkeypatch, tmp_path):
    """What the source finder is asked for reaches the fit of every island"""
    seen = []

    def fit_island(island, options, wcshelper, guess, convert):
        seen.append(options)
        return []

    monkeypatch.setattr(island_fit, "fit_island", fit_island)
    filename = str(tmp_path / "image.fits")
    fits.writeto(filename, field.finder.img, field.sim.header)
    sf.SourceFinder().find_sources_in_image(
        filename,
        rms=1.0,
        bkg=0.0,
        cores=1,
        progress=False,
        innerclip=6,
        outerclip=3,
        max_summits=2,
        docov=False,
        doislandflux=True,
    )
    expected = island_fit.FitOptions(
        innerclip=6,
        outerclip=3,
        max_summits=2,
        docov=False,
        dobias=False,
        doislandflux=True,
    )
    if len(seen) < SOURCES or set(seen) != {expected}:
        raise AssertionError(f"{len(seen)} islands were fitted with {set(seen)}")


# What says which source it is, and is the same in whichever process an island
# is fitted. The numbers that are measured are not: on Linux a peak differs in
# its last digits, by 5e-15 of its value, and on macOS it does not
IDENTITY = ["island", "source", "flags", "components", "pixels", "extent"]


@pytest.fixture(scope="module")
def processes():
    """Two processes that are started as the program starts them"""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=context) as pool:
        yield pool


def all_islands(field):
    return [make(field, island_data) for island_data in field.islands]


def check_same(sources, expected, exactly):
    """
    The sources of each island are the expected ones: exactly, or as from
    another process, where the measurements differ in their last digits. The
    sky coordinates differ most, by up to 1e-7 of their value, as the WCS helper
    is not exactly the same after it was sent there
    """
    if [len(s) for s in sources] != [len(s) for s in expected]:
        raise AssertionError("not the same number of sources for each island")
    for source, other in zip(sum(sources, []), sum(expected, [])):
        if type(source) is not type(other):
            raise AssertionError(f"a {type(source)} for a {type(other)}")
        for name in source.names:
            a, b = getattr(source, name), getattr(other, name)
            if name == "uuid" or (a != a and b != b):
                continue
            # the position as text follows ra and dec
            if isinstance(a, str) and not exactly:
                continue
            if exactly or name in IDENTITY:
                same = a == b
            elif name == "psf_pa":
                # the angle of a beam that is nearly round, in degrees: it is
                # near zero, where its last digits are a large part of it
                same = np.allclose(a, b, rtol=1e-6, atol=1e-8)
            else:
                same = np.allclose(a, b, rtol=1e-6, atol=0)
            if not same:
                raise AssertionError(f"{name} is {a} and not {b}")


def test_fit_batch(field):
    """The sources of each island, in the order of the islands"""
    islands = all_islands(field)
    wcshelper = field.finder.wcshelper
    sources = island_fit.fit_batch(islands, MEASURED, wcshelper)
    expected = [island_fit.fit_island(i, MEASURED, wcshelper) for i in islands]
    if len(sources) != SOURCES or [len(s) for s in sources] != [2] * SOURCES:
        raise AssertionError("not a component and an island for every island")
    check_same(sources, expected, exactly=True)
    if [s[0].island for s in sources] != [i.number for i in islands]:
        raise AssertionError("the sources are not in the order of the islands")


def test_fit_batch_goes_on_after_a_model_that_is_not_finite(field, monkeypatch):
    islands = all_islands(field)
    fit_island = island_fit.fit_island

    def failing(island, options, wcshelper):
        if island.number == islands[1].number:
            raise AegeanNaNModelError("a model that is not finite")
        return fit_island(island, options, wcshelper)

    monkeypatch.setattr(island_fit, "fit_island", failing)
    sources = island_fit.fit_batch(islands, OPTIONS, field.finder.wcshelper)
    if [len(s) for s in sources] != [1, 0] + [1] * (SOURCES - 2):
        raise AssertionError(f"{[len(s) for s in sources]} sources for the islands")


@pytest.mark.parametrize("batch", [1, 4, 100])
def test_fit_islands_in_batches(field, batch):
    """The batches do not change the sources or their order"""
    islands = all_islands(field)
    wcshelper = field.finder.wcshelper
    done = []
    sources = island_fit.fit_islands(
        islands, MEASURED, wcshelper, batch=batch, progress=done.append
    )
    check_same(sources, island_fit.fit_batch(islands, MEASURED, wcshelper), True)
    if sum(done) != SOURCES or len(done) != -(-SOURCES // batch):
        raise AssertionError(f"the progress was {done} for batches of {batch}")


def test_fit_islands_needs_a_batch_of_an_island_or_more(field):
    with pytest.raises(ValueError):
        island_fit.fit_islands([], OPTIONS, field.finder.wcshelper, batch=0)
    if island_fit.fit_islands([], OPTIONS, field.finder.wcshelper) != []:
        raise AssertionError("sources without islands")


def test_fit_islands_with_threads(field):
    """An executor in this process gives exactly the sources of no executor"""
    islands = all_islands(field)
    wcshelper = field.finder.wcshelper
    done = []
    with ThreadPoolExecutor(3) as threads:
        sources = island_fit.fit_islands(
            islands, MEASURED, wcshelper, threads, batch=2, progress=done.append
        )
    check_same(sources, island_fit.fit_batch(islands, MEASURED, wcshelper), True)
    if done != [2, 2, 2, 2, 1]:
        raise AssertionError(f"the progress was {done}")


def test_fit_islands_with_processes(field, processes):
    """
    Other processes give the same sources, in the same order, with measurements
    that agree to their last digits
    """
    islands = all_islands(field)
    wcshelper = field.finder.wcshelper
    sources = island_fit.fit_islands(islands, MEASURED, wcshelper, processes, batch=2)
    expected = island_fit.fit_batch(islands, MEASURED, wcshelper)
    check_same(sources, expected, exactly=False)
    check_pulls(field.sim, [s[0] for s in sources])


def test_fit_islands_stops_at_an_error(field):
    """An error in a batch is raised, and the batches after it are not waited for"""

    class Failing(ThreadPoolExecutor):
        def submit(self, fn, *args):
            return super().submit(self.fail, *args)

        @staticmethod
        def fail(islands, options, wcshelper):
            raise RuntimeError(f"a batch of {len(islands)} islands")

    with Failing(1) as executor, pytest.raises(RuntimeError, match="a batch of 4"):
        island_fit.fit_islands(
            all_islands(field), OPTIONS, field.finder.wcshelper, executor, batch=4
        )


def test_process_pool(field):
    """A pool of spawned processes, which fits islands"""
    with island_fit.process_pool(2) as pool:
        if not isinstance(pool, ProcessPoolExecutor):
            raise AssertionError(f"a {type(pool)}")
        if pool._mp_context.get_start_method() != "spawn":
            raise AssertionError("the processes are not spawned")
        islands = all_islands(field)[:3]
        wcshelper = field.finder.wcshelper
        sources = island_fit.fit_islands(islands, OPTIONS, wcshelper, pool, batch=2)
    check_same(sources, island_fit.fit_batch(islands, OPTIONS, wcshelper), False)


def test_no_process_pool_in_a_daemon(monkeypatch):
    """A daemon cannot start processes, so it gets no pool, and is told why"""

    class Daemon:
        daemon = True

    warnings = []
    monkeypatch.setattr(island_fit.multiprocessing, "current_process", Daemon)
    monkeypatch.setattr(island_fit.logger, "warning", warnings.append)
    if island_fit.process_pool(2) is not None:
        raise AssertionError("a pool of processes in a daemon")
    if len(warnings) != 1 or "daemon" not in warnings[0]:
        raise AssertionError(f"the warnings were {warnings}")
