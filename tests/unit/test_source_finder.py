#! /usr/bin/env python
"""
Test source_finder.py
"""

from __future__ import annotations

__author__ = "Paul Hancock"

import os
from copy import deepcopy

import numpy as np
import pytest
from astropy.io import fits

import simulate
from AegeanTools import _image_data, fitting, flags, models
from AegeanTools import source_finder as sf
from AegeanTools.exceptions import AegeanError
from AegeanTools.logging import logger
from AegeanTools.models import classify_catalog
from AegeanTools.regions import Region

try:
    from simulate import simulate_sources
except ImportError:
    # pytest finds tests/simulate.py, a run of this file as a script does not
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from simulate import simulate_sources


def test_psf_with_nans():
    """Test that a psf map with nans doesn't create a crash"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/synthetic_test.fits"
    psf = "tests/test_files/synthetic_test_psf.fits"
    # create a test psf map with all major axis being nans
    hdu = fits.open(psf)
    print(hdu[0].data.shape)
    hdu[0].data[0, :, :] = np.nan
    hdu.writeto("dlme_psf.fits", overwrite=True)

    try:
        _ = sfinder.find_sources_in_image(
            filename, cores=1, rms=0.5, bkg=0, imgpsf="dlme_psf.fits"
        )
    except AssertionError as e:
        os.remove("dlme_psf.fits")
        if "major" in e.args[0]:
            raise AssertionError("Broken on psf maps with nans")
        else:
            raise
    else:
        os.remove("dlme_psf.fits")
    return


def test_misc():
    """Test some random things"""
    sf.IslandFittingData()
    sf.DummyLM()
    sf.SourceFinder(ignored=None)


def test_helpers():
    """Test the helper functions"""
    # fix shape
    src = sf.ComponentSource()
    src.a = 1
    src.b = 2
    src.pa = 90
    src2 = deepcopy(src)
    sf.fix_shape(src2)
    if not (src.a == src2.b):
        raise AssertionError()
    if not (src.b == src2.a):
        raise AssertionError()
    if not (src.pa == src2.pa - 90):
        raise AssertionError()
    # pa limit
    if not (sf.pa_limit(-180.0) == 0.0):
        raise AssertionError()
    if not (sf.pa_limit(95.0) == -85.0):
        raise AssertionError()
    # theta limit
    if not (sf.theta_limit(0.0) == 0.0):
        raise AssertionError()
    if not (sf.theta_limit(np.pi) == 0.0):
        raise AssertionError()
    if not (sf.theta_limit(-3 * np.pi / 2) == np.pi / 2):
        raise AssertionError()
    # get_aux
    if not (np.all(a is None for a in sf.get_aux_files("_$_fkjfjl"))):
        raise AssertionError()
    aux_files = sf.get_aux_files("tests/test_files/1904-66_SIN.fits")
    if not (aux_files["rms"] == "tests/test_files/1904-66_SIN_rms.fits"):
        raise AssertionError()
    if not (aux_files["bkg"] == "tests/test_files/1904-66_SIN_bkg.fits"):
        raise AssertionError()
    if not (aux_files["mask"] == "tests/test_files/1904-66_SIN.mim"):
        raise AssertionError()


def test__make_bkg_rms():
    """Ensure that SourceFinder._make_bkg_rms works properly"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/1904-66_SIN.fits"
    sfinder.load_globals(filename)

    # check that we don't make mistake #163 again.
    if not np.all(sfinder.rmsimg[50:55, 50:55] > 0):
        raise AssertionError("RMS map is not positive in the middle")
    if not np.any(sfinder.bkgimg[50:55, 50:55] != 0):
        raise AssertionError("BKG map is all zero in the middle")


def test_load_globals():
    """Test load_globals"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/1904-66_SIN.fits"
    aux_files = sf.get_aux_files("tests/test_files/1904-66_SIN.fits")
    sfinder.load_globals(filename)
    if sfinder.img is None:
        raise AssertionError()

    del sfinder
    sfinder = sf.SourceFinder()
    sfinder.load_globals(
        filename, bkgin=aux_files["bkg"], rms=1, mask=aux_files["mask"]
    )
    # region isn't available due to healpy not being installed/required
    if sfinder.region is None:
        raise AssertionError()

    del sfinder
    sfinder = sf.SourceFinder()
    sfinder.load_globals(
        filename, bkgin=aux_files["bkg"], bkg=0, mask=aux_files["mask"]
    )
    # region isn't available due to healpy not being installed/required
    if sfinder.region is None:
        raise AssertionError()

    del sfinder
    sfinder = sf.SourceFinder()
    sfinder.load_globals(
        filename, bkgin=aux_files["bkg"], rms=1, bkg=0, mask=aux_files["mask"]
    )
    # region isn't available due to healpy not being installed/required
    if sfinder.region is None:
        raise AssertionError()

    del sfinder
    sfinder = sf.SourceFinder()
    sfinder.load_globals(filename, rmsin=aux_files["rms"], do_curve=False, mask="derp")
    if sfinder.region is not None:
        raise AssertionError()
    img = _image_data.load_aux_image(sfinder.img, filename)
    if img is None:
        raise AssertionError()

    del sfinder
    sfinder = sf.SourceFinder()
    aux_files = sf.get_aux_files("tests/test_files/1904-66_SIN.fits")
    from AegeanTools.regions import Region

    sfinder.load_globals(filename, rms=1, mask=Region())
    if sfinder.region is None:
        raise AssertionError()


def test_find_and_prior_sources():
    """Test find sources and prior sources"""
    try:
        sfinder = sf.SourceFinder()
        filename = "tests/test_files/synthetic_test.fits"
        nsrc = 98
        nisl = 97
        ntot = nsrc + nisl

        # vanilla source finding
        found = sfinder.find_sources_in_image(filename, cores=1, rms=0.5, bkg=0)
        if not (len(found) == nsrc):
            raise AssertionError(
                f"Vanilla source finding: wrong number of sources {len(found)}, expecting {nsrc}"
            )

        # source finding but not fitting
        found = sfinder.find_sources_in_image(
            filename, cores=1, max_summits=0, rms=0.5, bkg=0
        )
        if not (len(found) == (nsrc)):
            raise AssertionError(
                f"Finding not fitting: wrong number of sources {len(found)}, expecting {nsrc}"
            )

        # now with some options
        aux_files = sf.get_aux_files(filename)
        with open("dlme", "w") as outf:
            found2 = sfinder.find_sources_in_image(
                filename,
                doislandflux=True,
                outfile=outf,
                nonegative=False,
                rmsin=aux_files["rms"],
                bkgin=aux_files["bkg"],
                mask=aux_files["mask"],
                cores=1,
                docov=False,
            )
        if not (len(found2) == ntot):
            raise AssertionError(
                f"Fitting w aux files: wrong number of sources {len(found2)}, expecting {ntot}"
            )
        isle1 = found2[1]
        if not (isle1.int_flux > 0):
            raise AssertionError()
        if not (isle1.max_angular_size > 0):
            raise AssertionError()
        # we should have written some output file
        if not (os.path.exists("dlme")):
            raise AssertionError()
        os.remove("dlme")

        # some more tests, now using multiple cores
        cores = 2

        priorized = sfinder.priorized_fit_islands(
            filename,
            catalogue=found,
            doregroup=False,
            ratio=1.2,
            cores=cores,
            rmsin=aux_files["rms"],
            bkgin=aux_files["bkg"],
            docov=False,
        )
        if not (len(priorized) == (nsrc)):
            raise AssertionError(
                f"Multi cores: wrong number of sources {len(priorized)}, expecting {nsrc}"
            )

        with open("dlme", "w") as outf:
            priorized = sfinder.priorized_fit_islands(
                filename,
                catalogue=found,
                doregroup=True,
                cores=1,
                rmsin=aux_files["rms"],
                bkgin=aux_files["bkg"],
                outfile=outf,
                stage=1,
            )
        if not (len(priorized) == (nsrc)):
            raise AssertionError(
                f"Found the wrong number of sources {len(priorized)}, expecting {nsrc}"
            )
        if not (len(sfinder.priorized_fit_islands(filename, catalogue=[])) == 0):
            raise AssertionError()
        # we should have written some output file
        if not (os.path.exists("dlme")):
            raise AssertionError("Failed to create output file")
    finally:
        os.remove("dlme")


def dont_test_find_and_prior_parallel():
    """Test find/piroirze with parallel operation"""
    cores = 1

    filename = "tests/test_files/synthetic_test.fits"
    # vanilla source finding
    logger.info("basic fitting (no bkg/rms")
    sfinder = sf.SourceFinder()
    found = sfinder.find_sources_in_image(filename, cores=cores, bkg=0, rms=0.5)
    if not (len(found) == 98):
        raise AssertionError(f"found {len(found)} sources")
    # now with some options
    aux_files = sf.get_aux_files(filename)

    del sfinder
    logger.info("fitting with supplied bkg/rms and 2 cores")
    cores = 2
    sfinder = sf.SourceFinder()
    _ = sfinder.find_sources_in_image(
        filename,
        doislandflux=True,
        outfile=open("dlme", "w"),
        nonegative=False,
        rmsin=aux_files["rms"],
        bkgin=aux_files["bkg"],
        mask=aux_files["mask"],
        cores=cores,
    )

    logger.info("now priorised fitting")
    _ = sfinder.priorized_fit_islands(
        filename,
        catalogue=found,
        doregroup=True,
        cores=cores,
        outfile=open("dlme", "w"),
    )
    os.remove("dlme")

    del sfinder
    logger.info("fitting negative sources")
    sfinder = sf.SourceFinder()
    sfinder.find_sources_in_image(
        "tests/test_files/1904-66_SIN_neg.fits",
        doislandflux=True,
        nonegative=False,
        cores=cores,
    )


def test_slice_is_ignored_for_a_2d_image():
    """An image of two axes has no plane to choose, so it is searched whatever the slice"""
    filename = "tests/test_files/1904-66_SIN.fits"
    options = dict(cores=1, rms=0.5, bkg=0, progress=False)
    expected = sf.SourceFinder().find_sources_in_image(filename, **options)
    found = sf.SourceFinder().find_sources_in_image(filename, cube_index=2, **options)
    if len(expected) == 0:
        raise AssertionError("no source was found, so this tests nothing")
    if [str(s) for s in found] != [str(s) for s in expected]:
        raise AssertionError("the sources differ with cube_index=2")


def test_save_files():
    """Test that we can save files"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/small.fits"
    sfinder.save_background_files(image_filename=filename, outbase="dlme")
    for ext in ["bkg", "rms", "snr", "crv"]:
        if not (os.path.exists(f"dlme_{ext}.fits")):
            raise AssertionError()
        os.remove(f"dlme_{ext}.fits")


def test_save_image():
    """Test save_image"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/small.fits"
    _ = sfinder.find_sources_in_image(filename, cores=1, max_summits=0, blank=True)
    bfile = "dlme_blanked.fits"
    sfinder.save_image(bfile)
    if not (os.path.exists(bfile)):
        raise AssertionError()
    os.remove(bfile)


def test_blank_islands():
    """
    Blanking must remove the pixels of the islands that were found, and nothing
    else. It used to blank whole rows, or crash on an image that is wider than
    it is tall, which this one is.
    """
    filename = "tests/test_files/synthetic_test.fits"
    kwargs = dict(cores=1, rms=0.5, bkg=0, max_summits=0)

    plain = sf.SourceFinder()
    plain.find_sources_in_image(filename, **kwargs)
    # the pixels of the islands, as the finder makes them
    islands = sf.find_islands(
        plain.img, np.zeros_like(plain.img), plain.rmsimg, seed_clip=5, flood_clip=4
    )
    expected = np.zeros(plain.img.shape, dtype=bool)
    for island in islands:
        (xmin, xmax), (ymin, ymax) = island.bounding_box
        expected[xmin:xmax, ymin:ymax] |= ~island.mask

    blanked = sf.SourceFinder()
    blanked.find_sources_in_image(filename, blank=True, **kwargs)
    removed = np.isnan(blanked.img) & np.isfinite(plain.img)
    if not np.any(removed):
        raise AssertionError("nothing was blanked")
    if not np.array_equal(removed, expected):
        raise AssertionError(
            f"{removed.sum()} pixels were blanked, but the islands have "
            f"{expected.sum()}, and {np.sum(removed & ~expected)} of those blanked "
            "are not in an island"
        )

    # so there is nothing left to find in the blanked image
    blanked.save_image("blanked.fits")
    found = sf.SourceFinder().find_sources_in_image(
        "blanked.fits", cores=1, rms=0.5, bkg=0
    )
    os.remove("blanked.fits")
    if len(found) != 0:
        raise AssertionError(f"{len(found)} sources were found in the blanked image")


def test_esimate_lmfit_parinfo():
    """Test estimate_lmfit_parinfo"""
    sfinder = sf.SourceFinder()
    # the guess takes the beam from the image
    sfinder.load_globals("tests/test_files/1904-66_SIN.fits", rms=1, bkg=0)

    data = np.zeros(shape=(3, 3))
    rmsimg = np.ones(shape=(3, 3))

    # should hit isnegative
    data[1, 1] = -6
    # should hit outerclip is None
    outerclip = None
    # should run error because curve is the wrong shape
    curve = np.zeros((3, 4))
    try:
        sfinder.estimate_lmfit_parinfo(
            data=data, rmsimg=rmsimg, curve=curve, innerclip=5, outerclip=outerclip
        )
    except AssertionError as e:
        e.message = "Passed"
    else:
        raise AssertionError(
            "estimate_lmfit_parinfo should err when curve.shape != data.shape"
        )

    return


def test_island_contours():
    """Test that island contours are correct"""
    sfinder = sf.SourceFinder()
    filename = "tests/test_files/synthetic_test.fits"

    # vanilla source finding
    found = sfinder.find_sources_in_image(
        filename, cores=1, rms=0.5, bkg=0, doislandflux=True
    )

    components, islands, simples = classify_catalog(found)
    isle_0_contour = np.array(
        [
            (41, 405),
            (41, 406),
            (41, 407),
            (42, 407),
            (42, 408),
            (42, 409),
            (43, 409),
            (43, 410),
            (44, 410),
            (45, 410),
            (46, 410),
            (47, 410),
            (47, 409),
            (48, 409),
            (48, 408),
            (49, 408),
            (49, 407),
            (49, 406),
            (49, 405),
            (48, 405),
            (48, 404),
            (48, 403),
            (47, 403),
            (46, 403),
            (45, 403),
            (44, 403),
            (43, 403),
            (43, 404),
            (42, 404),
            (42, 405),
        ]
    )
    if not np.all(np.array(islands[0].contour) == isle_0_contour):
        raise AssertionError("Island contour for island 0 is incorrect")
    return


# for 3.0 functionality


def test_find_islands():
    im = np.ones((10, 12), dtype=np.float32)
    bkg = np.zeros_like(im)
    rms = np.ones_like(im)

    # test with no islands and no logger
    islands = sf.find_islands(im, bkg, rms)
    if len(islands) != 0:
        return AssertionError("Found islands where none existed")

    # now set just one island
    im[3:6, 4:7] *= 10
    # and have some pixels masked or below the clipping threshold
    im[6, 5] = np.nan
    im[4, 4] = 0
    # make the border nans
    im[0:3, :] = im[-1:, :] = np.nan
    im[:, 0] = im[:, -1] = np.nan

    islands = sf.find_islands(im, bkg, rms)

    if len(islands) != 1:
        raise AssertionError(
            f"Incorrect number of islands found {len(islands)}, expecting 1"
        )
    if not isinstance(islands[0], models.PixelIsland):
        raise AssertionError(
            f"Islands[0] is not a PixelIsland but instead a {type(islands[0])}"
        )

    correct_box = [[3, 6], [4, 7]]
    if not np.all(islands[0].bounding_box == correct_box):
        raise AssertionError(
            f"Bounding box incorrect, should be {correct_box}, but is {islands[0].bounding_box}"
        )

    # add another island that is between the seed/flood thresholds
    im[7:9, 2:5] = 4.5
    islands = sf.find_islands(im, bkg, rms)
    if len(islands) != 1:
        raise AssertionError(
            f"Incorrect number of islands found {len(islands)}, expecting 1"
        )

    return


def test_regions_used_in_finding():
    """Ensure that a region is use appropriately in source finding"""
    imfile = "tests/test_files/1904-66_SIN.fits"
    aux_files = sf.get_aux_files(imfile)
    # region outside of the test image
    reg1 = Region()
    reg1.add_circles(np.radians(10), np.radians(20), np.radians(1))
    # region that contains the test image
    reg2 = Region()
    reg2.add_circles(np.radians(286), np.radians(-66), np.radians(10))

    sfinder = sf.SourceFinder()
    sources = sfinder.find_sources_in_image(
        imfile, rmsin=aux_files["rms"], bkgin=aux_files["bkg"], cores=1, mask=reg1
    )
    if len(sources) > 0:
        raise AssertionError("Found sources outside of region specified.")

    del sfinder, sources
    sfinder = sf.SourceFinder()
    sources = sfinder.find_sources_in_image(
        imfile, rmsin=aux_files["rms"], bkgin=aux_files["bkg"], cores=1, mask=reg2
    )
    if len(sources) == 0:
        print(len(sources))
        raise AssertionError("Failed to find any islands within region specified.")

    return


def test_load_compressed_aux_files():
    """
    Test against issue #193: aegean failing to load bkg/rms files that were
    created with BANE --compress
    """
    background = "tests/test_files/1904-66_bkg_compressed.fits"
    noise = "tests/test_files/1904-66_rms_compressed.fits"
    image = "tests/test_files/1904-66_SIN.fits"

    sfinder = sf.SourceFinder()
    try:
        sfinder.load_globals(image, bkgin=background, rmsin=noise)
    except AegeanError as ae:
        raise AssertionError(ae)
    return


def test_unknown_errors():
    """
    If the covariance matrix can't be inverted then all the uncertainties must be
    -1 and the source flagged, as there is nothing to calculate them from
    """

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("singular matrix")

    filename, _ = simulate_sources(20, n=1)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fitting, "inv", singular)
        found = sf.SourceFinder().find_sources_in_image(
            filename, rms=1.0, bkg=0.0, innerclip=10, outerclip=5, docov=False, cores=1
        )
    os.remove(filename)
    if len(found) < 1:
        raise AssertionError("the source was not found")
    for s in found:
        for name in ["ra", "dec", "peak_flux", "int_flux", "a", "b", "pa"]:
            err = getattr(s, "err_" + name)
            if not err == -1:
                raise AssertionError(f"err_{name} is {err}, not -1")
        if not s.flags & flags.FITERR:
            raise AssertionError("the source is not flagged")


def test_errors_match_scatter():
    """
    The uncertainties must agree with how far the measurements are from the truth
    """
    # for one of these angles sx<sy in the fit, so that a/b have to be swapped
    for pa in [20, 70]:
        filename, positions = simulate_sources(pa)
        found = sf.SourceFinder().find_sources_in_image(
            filename, rms=1.0, bkg=0.0, innerclip=10, outerclip=5, docov=False, cores=1
        )
        os.remove(filename)
        islands = [s.island for s in found]
        found = [s for s in found if islands.count(s.island) == 1]
        if len(found) < 120:
            raise AssertionError(f"only {len(found)} sources were found")

        # a/b are in arcsec, and the area of the beam is 5x5 pixels
        truth = dict(peak_flux=60, int_flux=60 * 10 * 6 / 25, a=20, b=12, pa=pa)
        for name in ["ra", "dec", *truth]:
            pulls = []
            for s in found:
                offset = np.hypot(positions[:, 0] - s.ra, positions[:, 1] - s.dec)
                ra, dec = positions[np.argmin(offset)]
                true = dict(truth, ra=ra, dec=dec)[name]
                pulls.append((getattr(s, name) - true) / getattr(s, "err_" + name))
            # this is 1 if the uncertainties are correct
            ratio = np.sqrt(np.mean(np.square(pulls)))
            if not 0.8 < ratio < 1.25:
                raise AssertionError(
                    f"pa={pa}: error on {name} is wrong by a factor of {ratio:.2f}"
                )


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
            print("... PASS")


def test_find_sources_with_initialisers(tmp_path):
    """
    The initialisers that are asked for are the ones that guess the components
    of an island. A source of a third of the flux of another, one beam from it,
    has no maximum of its own: the peaks find one source, and the mixture two
    """
    half = simulate.BEAM / 2
    bright = (60.0, simulate.BEAM, simulate.BEAM, 0.0)
    faint = (20.0, simulate.BEAM, simulate.BEAM, 0.0)
    sim = simulate.simulate(
        ((0.0, -half, *bright), (0.0, half, *faint)),
        noise="model",
        n=3,
        seed=5,
        filename=str(tmp_path / "blends.fits"),
    )

    def blends(**kwargs):
        sfinder = sf.SourceFinder()
        found = sfinder.find_sources_in_image(
            sim.filename, cores=1, rms=1.0, bkg=0.0, progress=False, **kwargs
        )
        return sfinder, [s for s in found if s.peak_flux > 10]

    # the peaks are the only guess of an island, unless others are asked for
    sfinder, sources = blends()
    if sfinder.initialisers != ("peaks",) or len(sources) != 9:
        raise AssertionError(f"{len(sources)} sources at the peaks of 9 blends")
    sfinder, sources = blends(initialisers=["peaks", "prominent", "mixture"])
    if len(sources) != 18:
        raise AssertionError(f"{len(sources)} sources in 9 blends of two")
    if sfinder.initialisers != ("peaks", "prominent", "mixture"):
        raise AssertionError("not the initialisers that were asked for")
    # the mixture alone finds them too, and one name need not be in a list
    sfinder, sources = blends(initialisers="mixture")
    if sfinder.initialisers != ("mixture",) or len(sources) != 18:
        raise AssertionError(f"{len(sources)} sources with the mixture alone")

    # a name that is not known is refused before the image is loaded
    sfinder = sf.SourceFinder()
    with pytest.raises(ValueError, match="summits"):
        sfinder.find_sources_in_image(sim.filename, initialisers=["summits"])
    if sfinder.image is not None:
        raise AssertionError("the image was loaded")
