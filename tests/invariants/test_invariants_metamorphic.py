"""
Changes to an image that must change its catalogue, or its background and noise
maps, in a known way, whatever method made them.

The measurements agree to 1e-10 of their uncertainty or better as this is
written, so they are compared to 1e-6 of it.
"""

from __future__ import annotations

import collections
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest
from astropy.io import fits

import pinning
import simulate
from AegeanTools import BANE
from AegeanTools import source_finder as sf
from AegeanTools.exceptions import AegeanError
from AegeanTools.models import ComponentSource

pytestmark = pytest.mark.invariant

TOLERANCE = 1e-6
# A component that shares its island with others gets the tolerances that a
# pinned catalogue gives it. Another process can have another number of threads
# for linear algebra, as the workers of dask have one, and the matrix that
# weights the pixels then differs in its last digits. The fit of a blend that is
# close to degenerate makes more of that: 3e-4 of the uncertainty in the test
# image, with one build of the library. See tests/pinning.py
BLENDED_TOLERANCE = pinning.BLENDED_VALUE_TOLERANCE
BLENDED_RELATIVE_TOLERANCE = pinning.BLENDED_RELATIVE_TOLERANCE
CLIPS = dict(innerclip=10, outerclip=5)


@pytest.fixture(autouse=True)
def remove_images():
    """The images are megabytes each, and pytest keeps its temporary directories"""
    yield
    for name in ("simulated.fits", "changed.fits"):
        if os.path.exists(name):
            os.remove(name)


@pytest.fixture
def image():
    """64 extended sources in the noise that the default mode assumes"""
    sim = simulate.simulate(noise="model", n=8)
    data, header = fits.getdata(sim.filename), fits.getheader(sim.filename)
    return data, header, simulate.find(sim.filename, **CLIPS)


def find(data, header, **kwargs):
    fits.writeto("changed.fits", data, header, overwrite=True)
    return simulate.find("changed.fits", **CLIPS, **kwargs)


def compare(reference, sources, flux=1.0, background=0.0):
    """
    The sources must be those of the reference, with their fluxes and the
    uncertainties of those multiplied by flux
    """
    if len(reference) < 60:
        raise AssertionError(f"only {len(reference)} sources were found")
    for name in simulate.COLUMNS:
        known = sum(1 for s in reference if getattr(s, "err_" + name) > 0)
        if known < 0.95 * len(reference):
            raise AssertionError(f"only {known} sources have an uncertainty of {name}")
    if [(s.island, s.source, s.flags) for s in sources] != [
        (s.island, s.source, s.flags) for s in reference
    ]:
        raise AssertionError(
            f"the sources or their flags are not the same: {len(reference)} and {len(sources)}"
        )
    for name in simulate.COLUMNS:
        scale = flux if "flux" in name else 1.0
        for ref, new in zip(reference, sources):
            err = getattr(ref, "err_" + name)
            new_err = getattr(new, "err_" + name)
            if not err > 0:
                if new_err != err:
                    raise AssertionError(f"err_{name} of {ref!r}: {err} -> {new_err}")
                continue
            shift = abs(getattr(new, name) / scale - getattr(ref, name)) / err
            if not shift < TOLERANCE:
                raise AssertionError(
                    f"{name} of {ref!r} moved by {shift:.2g} of its uncertainty"
                )
            change = abs(new_err / abs(scale) - err) / err
            if not change < TOLERANCE:
                raise AssertionError(
                    f"err_{name} of {ref!r} changed by a factor of {change:.2g}"
                )
    for ref, new in zip(reference, sources):
        if not np.isclose(new.local_rms, abs(flux) * ref.local_rms, rtol=TOLERANCE):
            raise AssertionError(
                f"local_rms of {ref!r}: {ref.local_rms} -> {new.local_rms}"
            )
        if not np.isclose(new.background, background, rtol=TOLERANCE, atol=TOLERANCE):
            raise AssertionError(f"background of {ref!r} is {new.background}")


def test_repeat(image):
    """The same image gives exactly the same catalogue, apart from the uuids"""
    data, header, reference = image
    again = find(data, header)
    names = [n for n in type(reference[0]).names if n != "uuid"]
    for ref, new in zip(reference, again):
        for name in names:
            if getattr(ref, name) != getattr(new, name):
                raise AssertionError(
                    f"{name} of {ref!r}: {getattr(ref, name)} -> {getattr(new, name)}"
                )
    if len(reference) != len(again):
        raise AssertionError("the number of sources changed")


@pytest.mark.parametrize("factor", [3.0, 1e-3])
def test_units(image, factor):
    """
    An image in other units of flux has the same sources, with their fluxes in
    those units
    """
    data, header, reference = image
    compare(reference, find(factor * data, header, rms=factor), flux=factor)


def test_negative(image):
    """A negative source is measured as the positive one is"""
    data, header, reference = image
    sources = find(-data, header, nonegative=False, nopositive=True)
    compare(reference, sources, flux=-1.0)


def test_background(image):
    """A constant that is added to the image and given as the background"""
    data, header, reference = image
    compare(reference, find(data + 5.0, header, bkg=5.0), background=5.0)


def test_position_in_the_image(image):
    """
    Where the sources are in the array does not matter: more blank pixels
    around the image, with the same coordinates, give the same catalogue
    """
    data, header, reference = image
    rows, cols = 13, 29
    padded = np.full((data.shape[0] + rows + 5, data.shape[1] + cols + 3), np.nan)
    padded[rows : rows + data.shape[0], cols : cols + data.shape[1]] = data
    moved = header.copy()
    moved["CRPIX1"] += cols
    moved["CRPIX2"] += rows
    compare(reference, find(padded, moved))


@pytest.fixture(scope="module")
def processes():
    """Two other processes, started as the program starts them"""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=context) as pool:
        yield pool


def test_executor(image, processes):
    """Who fits the islands does not matter: other processes give the same sources"""
    data, header, reference = image
    compare(reference, find(data, header, executor=processes))


FILES = "tests/test_files/"
TEST_IMAGES = {
    # a real image, with its islands and the negative sources
    "real": dict(
        filename=FILES + "1904-66_SIN.fits",
        rmsin=FILES + "1904-66_SIN_rms.fits",
        bkgin=FILES + "1904-66_SIN_bkg.fits",
        doislandflux=True,
        nonegative=False,
    ),
    # other options than those that a fit has if it is not told
    "options": dict(
        filename=FILES + "1904-66_SIN.fits",
        rmsin=FILES + "1904-66_SIN_rms.fits",
        bkgin=FILES + "1904-66_SIN_bkg.fits",
        docov=False,
        max_summits=1,
        innerclip=6,
        outerclip=3,
    ),
    # a map of the psf, which is sent to the other processes
    "psf": dict(
        filename=FILES + "synthetic_test.fits",
        rmsin=FILES + "synthetic_test_rms.fits",
        bkgin=FILES + "synthetic_test_bkg.fits",
        imgpsf=FILES + "synthetic_test_psf.fits",
    ),
}


def same_catalogue(reference, sources):
    """
    The sources are those of the reference, in the same order: a measurement to
    TOLERANCE of its uncertainty, and what has none to TOLERANCE of its value.
    A component that shares its island gets the tolerances of a blend.
    """
    if len(reference) < 50:
        raise AssertionError(f"only {len(reference)} sources were found")
    if [(type(s), s.island, s.flags) for s in sources] != [
        (type(s), s.island, s.flags) for s in reference
    ]:
        raise AssertionError(
            f"the sources or their flags are not the same: {len(reference)} and {len(sources)}"
        )
    components = collections.Counter(
        s.island for s in reference if isinstance(s, ComponentSource)
    )
    for ref, new in zip(reference, sources):
        blended = isinstance(ref, ComponentSource) and components[ref.island] > 1
        tolerance = BLENDED_TOLERANCE if blended else TOLERANCE
        relative = BLENDED_RELATIVE_TOLERANCE if blended else TOLERANCE
        for name in ref.names:
            a, b = getattr(ref, name), getattr(new, name)
            # the position as text follows ra and dec
            if name == "uuid" or isinstance(a, str):
                continue
            err = getattr(ref, "err_" + name, None)
            if isinstance(a, list):
                same = a == b
            elif err is not None and err > 0:
                same = abs(b - a) < tolerance * err
            else:
                same = np.isclose(b, a, rtol=relative, atol=1e-9, equal_nan=True)
            if not same:
                raise AssertionError(f"{name} of {ref!r}: {a} -> {b}")


@pytest.mark.parametrize("name", sorted(TEST_IMAGES))
def test_executor_on_a_test_image(name, processes):
    options = dict(TEST_IMAGES[name], cores=1, progress=False)
    reference = sf.SourceFinder().find_sources_in_image(**options)
    sources = sf.SourceFinder().find_sources_in_image(**options, executor=processes)
    same_catalogue(reference, sources)
    if name == "options":
        # or the options would not show in the catalogue
        usual = dict(options, docov=True, max_summits=None, innerclip=5, outerclip=4)
        default = sf.SourceFinder().find_sources_in_image(**usual)
        if [s.peak_flux for s in default] == [s.peak_flux for s in reference]:
            raise AssertionError("the options make no difference to the catalogue")


def test_executor_blanks_the_pixels_of_the_islands(processes):
    """
    The islands are blanked after they are fitted, where without an executor
    each is blanked before the next is fitted, and it is the same
    """
    options = dict(TEST_IMAGES["real"], cores=1, progress=False, blank=True)
    one, other = sf.SourceFinder(), sf.SourceFinder()
    reference = one.find_sources_in_image(**options)
    sources = other.find_sources_in_image(**options, executor=processes)
    same_catalogue(reference, sources)
    if not np.array_equal(np.isnan(one.img), np.isnan(other.img)):
        raise AssertionError("other pixels are blanked with an executor")
    kept = sf.SourceFinder()
    kept.find_sources_in_image(**dict(options, blank=False))
    if np.isnan(other.img).sum() <= np.isnan(kept.img).sum():
        raise AssertionError("no pixel was blanked, so this tests nothing")


# The maps are 32 bit, and are compared with the noise as the background is near zero
BANE_TOLERANCE = 1e-5
REAL = "tests/test_files/1904-66_SIN.fits"


@pytest.fixture
def maps():
    return (
        fits.getdata(REAL),
        fits.getheader(REAL),
        *BANE.filter_image(REAL, None, cores=1),
    )


def bane(data, header, cores=1):
    fits.writeto("changed.fits", data, header, overwrite=True)
    return BANE.filter_image("changed.fits", None, cores=cores)


def compare_maps(name, found, expected, noise):
    if not np.array_equal(np.isnan(found), np.isnan(expected)):
        raise AssertionError(f"the {name} map is blank in other pixels")
    worst = np.nanmax(np.abs(found - expected) / noise)
    if not worst < BANE_TOLERANCE:
        raise AssertionError(f"the {name} map is wrong by {worst:.2g} of the noise")


def test_bane_constant(maps):
    """A constant that is added to the image is added to the background"""
    data, header, bkg, rms = maps
    new_bkg, new_rms = bane(data + 0.5, header)
    compare_maps("background", new_bkg, bkg + 0.5, rms)
    compare_maps("noise", new_rms, rms, rms)


@pytest.mark.parametrize("factor", [3.0, -1.0, 1e-3])
def test_bane_units(maps, factor):
    """An image in other units of flux has its maps in those units"""
    data, header, bkg, rms = maps
    new_bkg, new_rms = bane(factor * data, header)
    compare_maps("background", new_bkg, factor * bkg, abs(factor) * rms)
    compare_maps("noise", new_rms, abs(factor) * rms, abs(factor) * rms)


def test_bane_cores(maps):
    """The maps do not depend on the number of cores"""
    data, header, bkg, rms = maps
    new_bkg, new_rms = bane(data, header, cores=4)
    if not np.array_equal(new_bkg, bkg, equal_nan=True):
        raise AssertionError("the background map depends on the number of cores")
    if not np.array_equal(new_rms, rms, equal_nan=True):
        raise AssertionError("the noise map depends on the number of cores")


@pytest.fixture
def cube_maps():
    """
    A cube of three planes that differ, and the maps that BANE makes of it: as
    cubes (cube_bkg.fits, cube_rms.fits) and as images of each plane
    (plane0_bkg.fits and so on)
    """
    image, header = fits.getdata(REAL), fits.getheader(REAL)
    # the planes differ by a little, so that the maps of the wrong plane give
    # another catalogue and not one island of everything
    planes = np.array([image * (1 + k / 20) for k in range(3)], dtype=np.float32)
    fits.writeto("cube.fits", planes, header)
    BANE.filter_cube("cube.fits", "cube", cores=2)
    for index in range(len(planes)):
        BANE.filter_image("cube.fits", f"plane{index}", cores=2, cube_index=index)
    return planes


def find_in_plane(index, maps, filename="cube.fits"):
    """The sources of a plane of the cube, with the maps of that name"""
    return sf.SourceFinder().find_sources_in_image(
        filename,
        cube_index=index,
        bkgin=f"{maps}_bkg.fits",
        rmsin=f"{maps}_rms.fits",
        cores=1,
        progress=False,
    )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_maps_that_are_cubes_are_read_at_the_plane_of_the_image(cube_maps, index):
    """
    A plane of a cube gives the same catalogue with the maps of the whole cube
    as with the maps of that plane alone
    """
    reference = find_in_plane(index, f"plane{index}")
    sources = find_in_plane(index, "cube")
    same_catalogue(reference, sources)
    for name in ("peak_flux", "local_rms", "background", "ra", "dec"):
        if [getattr(s, name) for s in sources] != [getattr(s, name) for s in reference]:
            raise AssertionError(f"{name} is not the same with the maps as cubes")
    # and it is the plane of the image that was read, which differs from the others
    finder = sf.SourceFinder()
    finder.load_globals(
        "cube.fits",
        cube_index=index,
        bkgin="cube_bkg.fits",
        rmsin="cube_rms.fits",
        do_curve=False,
    )
    for kind, loaded in (("bkg", finder.bkgimg), ("rms", finder.rmsimg)):
        maps = fits.getdata(f"cube_{kind}.fits")
        if not np.array_equal(loaded, maps[index], equal_nan=True):
            raise AssertionError(f"plane {index} of {kind} was not the one loaded")
        if np.array_equal(loaded, maps[(index + 1) % 3], equal_nan=True):
            raise AssertionError(f"the planes of {kind} do not differ")


@pytest.mark.parametrize("name", ["1904-66_SIN_3d.fits", "small_4D.fits"])
def test_the_first_plane_is_searched_when_no_slice_is_given(name):
    """An image of more than two axes does not need a slice to be searched"""
    options = dict(filename=FILES + name, cores=1, progress=False)
    reference = sf.SourceFinder().find_sources_in_image(**options, cube_index=0)
    sources = sf.SourceFinder().find_sources_in_image(**options)
    if len(reference) < 2:
        raise AssertionError(f"only {len(reference)} sources were found")
    for attribute in ("ra", "dec", "peak_flux", "local_rms", "flags"):
        found = [getattr(s, attribute) for s in sources]
        if found != [getattr(s, attribute) for s in reference]:
            raise AssertionError(f"{attribute} is not that of the first plane")


def test_maps_of_another_number_of_planes_are_refused(cube_maps):
    """
    There is no saying which plane of a map is meant when it has neither one
    plane nor as many as the image
    """
    header = fits.getheader("cube_rms.fits")
    for kind in ("bkg", "rms"):
        fits.writeto(f"two_{kind}.fits", fits.getdata(f"cube_{kind}.fits")[:2], header)
    with pytest.raises(AegeanError, match="2 planes was given for an image of 3"):
        find_in_plane(1, "two")
    # nor is a cube a map of an image of one plane
    fits.writeto("image.fits", cube_maps[0], fits.getheader(REAL))
    with pytest.raises(AegeanError, match="3 planes was given for an image of 1"):
        find_in_plane(0, "cube", filename="image.fits")
