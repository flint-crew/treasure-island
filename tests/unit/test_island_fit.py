"""
Test _island_fit.py: the steps of the fit of an island, each on a small case
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

import simulate
from AegeanTools import _island_fit as island_fit
from AegeanTools import flags
from AegeanTools import source_finder as sf
from AegeanTools.models import IslandFittingData

INNERCLIP, OUTERCLIP = 5, 4


@pytest.fixture
def finder():
    """A source finder that has loaded an image of 2 x 2 sources"""
    sim = simulate.simulate(noise="model", n=2, seed=7)
    sfinder = sf.SourceFinder()
    sfinder.load_globals(sim.filename, rms=1.0, bkg=0.0)
    os.remove(sim.filename)
    return sfinder


def islands_of(sfinder):
    """The islands of the image of a source finder, as they are given to the fit"""
    found = sf.find_islands(
        im=sfinder.img,
        bkg=np.zeros_like(sfinder.img),
        rms=sfinder.rmsimg,
        seed_clip=INNERCLIP,
        flood_clip=OUTERCLIP,
        wcs=sfinder.wcshelper,
    )
    islands = []
    for number, island in enumerate(found, start=1):
        [[xmin, xmax], [ymin, ymax]] = island.bounding_box
        data = sfinder.img[xmin:xmax, ymin:ymax].copy()
        data[island.mask] = np.nan
        islands.append(
            IslandFittingData(
                number,
                data,
                (INNERCLIP, OUTERCLIP, None),
                (xmin, xmax, ymin, ymax),
                False,
            )
        )
    return islands


def make(sfinder, island_data):
    return island_fit.make_island(
        island_data, sfinder.img, sfinder.bkgimg, sfinder.rmsimg, sfinder.wcshelper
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


def test_make_island(finder):
    islands = islands_of(finder)
    if len(islands) != 4:
        raise AssertionError(f"{len(islands)} islands")
    for island_data in islands:
        island = make(finder, island_data)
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
        if island.curvature.shape != island.data.shape:
            raise AssertionError("the curvature does not have the shape of the data")
        # the source is a maximum
        peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
        if island.curvature[peak] != -1:
            raise AssertionError("the peak of the island is not a maximum")
        beam = finder.wcshelper.get_psf_pix2pix((xmin + xmax) / 2, (ymin + ymax) / 2)
        if (island.pixbeam.a, island.pixbeam.b, island.pixbeam.pa) != tuple(beam):
            raise AssertionError("the beam is not the one at the centre of the box")
        if (island.innerclip, island.outerclip, island.max_summits) != (
            INNERCLIP,
            OUTERCLIP,
            None,
        ):
            raise AssertionError("the clips are not those that were given")


def test_an_island_can_not_be_changed(finder):
    island = make(finder, islands_of(finder)[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        island.number = 2


def test_no_island_without_a_beam(finder, monkeypatch):
    island_data = islands_of(finder)[0]
    monkeypatch.setattr(
        finder.wcshelper, "get_psf_pix2pix", lambda x, y: (np.nan, np.nan, np.nan)
    )
    if make(finder, island_data) is not None:
        raise AssertionError("an island was made where there is no beam")


def guess(sfinder, island):
    """The model that the fit of an island starts from"""
    return sfinder.estimate_lmfit_parinfo(
        island.data,
        island.rms,
        island.curvature,
        island.innerclip,
        island.outerclip,
        offsets=[island.xmin, island.ymin],
        max_summits=island.max_summits,
    )


@pytest.mark.parametrize("docov", [True, False])
def test_fit_pixels(finder, docov):
    """The fit is the one that the source finder reports"""
    finder.docov = docov
    for island_data in islands_of(finder):
        island = make(finder, island_data)
        noise = np.nanmax(island.rms)
        fit = island_fit.fit_pixels(
            island.data, guess(finder, island), island.pixbeam, noise, docov
        )
        if not (fit.result.success and fit.result.errorbars):
            raise AssertionError("the fit failed")
        (source,) = finder._fit_island(island_data)
        if fit.model["c0_amp"].value != source.peak_flux:
            raise AssertionError("the peak is not the one of the source finder")
        if fit.model["c0_amp"].stderr != source.err_peak_flux:
            raise AssertionError("the uncertainty is not the one of the source finder")
        # the simulated source has a peak of 60 times the noise
        if abs(source.peak_flux - 60) > 5 * source.err_peak_flux:
            raise AssertionError(f"a peak of {source.peak_flux}")


def test_fit_pixels_with_and_without_the_covariance(finder):
    """The correlation of the noise changes the fit and its uncertainties"""
    island = make(finder, islands_of(finder)[0])
    noise = np.nanmax(island.rms)
    fits = [
        island_fit.fit_pixels(
            island.data, guess(finder, island), island.pixbeam, noise, docov
        )
        for docov in (True, False)
    ]
    for name in ("c0_amp", "c0_xo", "c0_sx"):
        with_cov, without = (fit.model[name] for fit in fits)
        if with_cov.value == without.value or with_cov.stderr <= without.stderr:
            raise AssertionError(
                f"{name}: {with_cov.value} +- {with_cov.stderr} with the covariance, "
                f"{without.value} +- {without.stderr} without"
            )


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


def test_initial_parameters(finder):
    """One component for each simulated source, at its peak and with the beam"""
    for island_data in islands_of(finder):
        island = make(finder, island_data)
        params = island_fit.initial_parameters(
            island.data,
            island.rms,
            island.curvature,
            island.innerclip,
            island.outerclip,
            (island.xmin, island.ymin),
            island.max_summits,
            finder.wcshelper,
        )
        if params["components"].value != 1:
            raise AssertionError(f"{params['components'].value} components")
        peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
        if (params["c0_xo"].value, params["c0_yo"].value) != peak:
            raise AssertionError("the component does not start at the peak")
        if params["c0_amp"].value != np.nanmax(island.data):
            raise AssertionError("the component does not start with the peak flux")
        if not np.isclose(params["c0_sy"].value, island.pixbeam.b * island_fit.FWHM2CC):
            raise AssertionError("the component does not start with the beam")
        # the method of the source finder is this function
        if guess(finder, island) != params:
            raise AssertionError("estimate_lmfit_parinfo gives another model")


def test_initial_parameters_of_many_components(finder):
    """max_summits limits the components that are fitted, not those that are found"""
    data = np.full((9, 20), 5.0)
    data[4, 4], data[4, 10], data[4, 16] = 30.0, 20.0, 10.0
    curve = island_fit.curvature(data, 0, 9, 0, 20)
    arguments = (data, np.ones_like(data), curve, 5, 4, (0, 0))
    params = island_fit.initial_parameters(*arguments, None, finder.wcshelper)
    if params["components"].value != 3:
        raise AssertionError(f"{params['components'].value} components")
    # the brightest first
    if [params[f"c{i}_amp"].value for i in range(3)] != [30.0, 20.0, 10.0]:
        raise AssertionError("the components are not in order of their peaks")
    limited = island_fit.initial_parameters(*arguments, 2, finder.wcshelper)
    if [limited[f"c{i}_amp"].vary for i in range(3)] != [True, True, False]:
        raise AssertionError("max_summits does not fix the third component")


def test_no_initial_parameters_without_a_summit(finder):
    """A flat island has no maximum, so there is nothing to fit"""
    data = np.full((5, 5), 6.0)
    curve = np.zeros((5, 5), dtype=np.int8)
    params = island_fit.initial_parameters(
        data, np.ones_like(data), curve, 5, 4, (0, 0), None, finder.wcshelper
    )
    if params is not None:
        raise AssertionError("a model for an island without a summit")


def fitted(sfinder, island):
    noise = np.nanmax(island.rms)
    return island_fit.fit_pixels(
        island.data, guess(sfinder, island), island.pixbeam, noise, sfinder.docov
    )


def components_of(sfinder, island, fit):
    return island_fit.to_components(
        fit.result,
        fit.model,
        island.number,
        island.xmin,
        island.ymin,
        0,
        island.bkg,
        island.rms,
        sfinder.wcshelper,
    )


def test_to_components(finder):
    """The components are those that the source finder reports"""
    for island_data in islands_of(finder):
        island = make(finder, island_data)
        (component,) = components_of(finder, island, fitted(finder, island))
        (expected,) = finder._fit_island(island_data)
        for name in component.names:
            if name == "uuid":
                continue
            if getattr(component, name) != getattr(expected, name):
                raise AssertionError(f"{name} is not that of the source finder")
        if (component.island, component.source) != (island.number, 0):
            raise AssertionError("the component is not numbered after its island")
        if component.local_rms != 1.0 or component.background != 0.0:
            raise AssertionError("not the noise and the background of the maps")


def test_to_components_adds_the_flags_that_are_given(finder):
    island = make(finder, islands_of(finder)[0])
    fit = fitted(finder, island)
    (component,) = island_fit.to_components(
        fit.result,
        fit.model,
        island.number,
        island.xmin,
        island.ymin,
        flags.FITERR,
        island.bkg,
        island.rms,
        finder.wcshelper,
    )
    if not component.flags & flags.FITERR:
        raise AssertionError("the flag is not on the component")


def test_to_island_source(finder):
    """The island that is measured is the one that the source finder reports"""
    for island_data in islands_of(finder):
        island = make(finder, island_data)
        offsets = (island.xmin, island.xmax, island.ymin, island.ymax)
        measured = island_fit.to_island_source(
            island.data,
            island.number,
            1,
            offsets,
            island.outerclip,
            island.bkg,
            island.rms,
            finder.wcshelper,
        )
        island_data.doislandflux = True
        _, expected = finder._fit_island(island_data)
        for name in measured.names:
            if name == "uuid":
                continue
            a, b = getattr(measured, name), getattr(expected, name)
            # the uncertainty of the flux of an island is not known, and is blank
            if a != b and not (name == "err_int_flux" and np.isnan(a) and np.isnan(b)):
                raise AssertionError(f"{name} is not that of the source finder")
        if measured.pixels != np.isfinite(island.data).sum():
            raise AssertionError("not the number of pixels of the island")
        if measured.extent != list(offsets):
            raise AssertionError("not the box of the island")


def test_blank_island(finder):
    """Only the pixels of the island are blanked, and all of them"""
    islands = [make(finder, island_data) for island_data in islands_of(finder)]
    before = finder.img.copy()
    island = islands[0]
    island_fit.blank_island(
        finder.img, island.data, island.rms, island.outerclip, island.xmin, island.ymin
    )
    blanked = np.isnan(finder.img) & np.isfinite(before)
    expected = np.zeros_like(blanked)
    expected[island.xmin : island.xmax, island.ymin : island.ymax] = np.isfinite(
        island.data
    )
    if not np.array_equal(blanked, expected):
        raise AssertionError("the blanked pixels are not those of the island")


def test_the_limits_of_shape_and_angle():
    component = island_fit.ComponentSource()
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


def test_fit_island(finder):
    """The whole chain gives the sources that the source finder reports"""
    for island_data in islands_of(finder):
        island_data.doislandflux = True
        island = make(finder, island_data)
        sources = island_fit.fit_island(island, finder.wcshelper, finder.docov)
        expected = finder._fit_island(island_data)
        if [type(s) for s in sources] != [
            island_fit.ComponentSource,
            island_fit.IslandSource,
        ]:
            raise AssertionError("not one component and its island")
        for source, other in zip(sources, expected):
            for name in source.names:
                a, b = getattr(source, name), getattr(other, name)
                if name != "uuid" and a != b and not (np.isnan(a) and np.isnan(b)):
                    raise AssertionError(f"{name} is not that of the source finder")


def test_fit_island_without_a_summit(finder):
    """An island in which no component is found gives no sources"""
    island = make(finder, islands_of(finder)[0])
    flat = dataclasses.replace(
        island, curvature=np.zeros_like(island.curvature), doislandflux=True
    )
    if island_fit.fit_island(flat, finder.wcshelper, True) != []:
        raise AssertionError("sources for an island without a summit")


@pytest.mark.parametrize(
    "pixels, expected", [(5, flags.FIXED2PSF), (3, flags.FIXED2PSF | flags.FITERRSMALL)]
)
def test_fit_island_with_few_pixels(finder, pixels, expected):
    """A small island gets the shape of the beam, and flags that say so"""
    island = make(finder, islands_of(finder)[0])
    peak = np.unravel_index(np.nanargmax(island.data), island.data.shape)
    data = np.full_like(island.data, np.nan)
    # the peak and its neighbours in its row
    columns = slice(peak[1] - pixels // 2, peak[1] + pixels // 2 + 1)
    data[peak[0], columns] = island.data[peak[0], columns]
    (component,) = island_fit.fit_island(
        dataclasses.replace(island, data=data), finder.wcshelper, True
    )
    if component.flags & expected != expected:
        raise AssertionError(f"flags {component.flags} for {pixels} pixels")
    # the major axis starts 1% above the minor one, and stays there
    if not np.allclose(
        (component.a, component.b), (component.psf_a, component.psf_b), rtol=0.011
    ):
        raise AssertionError(
            f"a shape of {component.a} x {component.b} for a beam of "
            f"{component.psf_a} x {component.psf_b}"
        )
    # an uncertainty that is not known is flagged
    if component.err_peak_flux == -1 and not component.flags & flags.FITERR:
        raise AssertionError("no uncertainty of the peak, and no flag for it")


def test_fit_island_takes_its_steps_as_arguments(finder):
    """The initial guess and the conversion are the functions that are given"""
    island = make(finder, islands_of(finder)[0])
    (expected,) = island_fit.fit_island(island, finder.wcshelper, True)
    seen = []

    def guess(island, wcshelper):
        seen.append("guess")
        return island_fit.guess_island(island, wcshelper)

    def convert(island, result, model, is_flag, wcshelper):
        seen.append("convert")
        sources = island_fit.island_sources(island, result, model, is_flag, wcshelper)
        for source in sources:
            source.flags |= flags.WCSERR
        return sources

    (source,) = island_fit.fit_island(
        island, finder.wcshelper, True, guess=guess, convert=convert
    )
    if seen != ["guess", "convert"]:
        raise AssertionError(f"the steps that were called: {seen}")
    if source.peak_flux != expected.peak_flux or not source.flags & flags.WCSERR:
        raise AssertionError("not the sources of the conversion that was given")

    # without a model there is nothing to fit, and nothing to convert
    sources = island_fit.fit_island(
        island, finder.wcshelper, True, guess=lambda island, wcs: None, convert=convert
    )
    if sources != [] or seen != ["guess", "convert"]:
        raise AssertionError("sources, or a conversion, without an initial guess")


def test_the_default_steps_of_fit_island(finder):
    """An island is guessed and converted as its arrays are"""
    island_data = islands_of(finder)[0]
    island_data.doislandflux = True
    island = make(finder, island_data)
    if island_fit.guess_island(island, finder.wcshelper) != guess(finder, island):
        raise AssertionError("guess_island is not the initial guess of the island")
    fit = fitted(finder, island)
    sources = island_fit.island_sources(
        island, fit.result, fit.model, 0, finder.wcshelper
    )
    if [type(s) for s in sources] != [
        island_fit.ComponentSource,
        island_fit.IslandSource,
    ]:
        raise AssertionError("not one component and its island")
    if sources[1].components != 1 or sources[0].island != island.number:
        raise AssertionError("the island does not have its component")
