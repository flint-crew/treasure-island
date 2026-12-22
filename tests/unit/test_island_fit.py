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
