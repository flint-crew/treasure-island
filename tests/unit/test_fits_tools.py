#! /usr/bin/env python
"""
Test fits_interp.py
"""

from __future__ import annotations

__author__ = "Paul Hancock"

import os

import numpy as np
import pytest
from astropy.io import fits

from AegeanTools import fits_tools
from AegeanTools.angle_tools import gcd
from AegeanTools.exceptions import AegeanError
from AegeanTools.wcs_helpers import WCSHelper


def test_load_file_or_hdu():
    """Test that we can 'open' either a file or HDU"""
    fname = "tests/test_files/1904-66_AIT.fits"
    hdulist = fits.open(fname)
    if fits_tools.load_file_or_hdu(hdulist) is not hdulist:
        raise AssertionError()


def test_compress():
    """Test the compression functionality"""
    # return None when the factor is not a positive integer
    if fits_tools.compress(None, factor=-1) is not None:
        raise AssertionError()
    if fits_tools.compress(None, factor=0.3) is not None:
        raise AssertionError()
    if fits_tools.compress(None, factor=0) is not None:
        raise AssertionError()
    # test with factor = 10 for speed
    fname = "tests/test_files/1904-66_AIT.fits"
    hdulist = fits.open(fname)
    cd1 = hdulist[0].header["CDELT1"]
    cd2 = hdulist[0].header["CDELT2"]
    # compress using CDELT1 and CDELT2
    if not (isinstance(fits_tools.compress(hdulist, factor=10), fits.HDUList)):
        raise AssertionError()
    hdulist[0].header["CD1_1"] = cd1
    del hdulist[0].header["CDELT1"]
    hdulist[0].header["CD2_2"] = cd2
    del hdulist[0].header["CDELT2"]
    # compress using CD1_1 and CDELT2_2 instead
    if not (isinstance(fits_tools.compress(hdulist, factor=10), fits.HDUList)):
        raise AssertionError()
    # now strip CD2_2 and we should get error
    del hdulist[0].header["CD2_2"]
    if fits_tools.compress(hdulist, factor=10) is not None:
        raise AssertionError()
    # same for CD1_1
    del hdulist[0].header["CD1_1"]
    if fits_tools.compress(hdulist, factor=10) is not None:
        raise AssertionError()


def test_expand():
    """Test the expand function"""
    fname = "tests/test_files/1904-66_AIT.fits"
    hdulist = fits.open(fname)
    hdulist[0].data[:] = 1.0
    compressed = fits_tools.compress(hdulist, factor=10)
    expanded = fits_tools.expand(compressed)

    # the uncompressed hdu list is missing header keys so test that this gives the expected result
    if expanded is not hdulist:
        raise AssertionError()

    # ensure that the interpolation isn't completely incorrect
    if not np.all(expanded[0].data == 1.0):
        raise AssertionError("image is not all 1.0")

    # now mix up the CDELT and CD keys
    # reload because we pass references
    compressed = fits_tools.compress(fname, factor=10)
    compressed[0].header["CD1_1"] = compressed[0].header["CDELT1"]
    del compressed[0].header["CDELT1"]
    compressed[0].header["CD2_2"] = compressed[0].header["CDELT2"]
    del compressed[0].header["CDELT2"]
    if not (isinstance(fits_tools.expand(compressed), fits.HDUList)):
        raise AssertionError("CD1_1/CD2_2 doesn't work")

    # now strip CD2_2 and we should return None
    compressed = fits_tools.compress(fname, factor=10)
    del compressed[0].header["CDELT2"]
    if fits_tools.expand(compressed) is not None:
        raise AssertionError()
    # same for CD1_1
    del compressed[0].header["CDELT1"]
    if fits_tools.expand(compressed) is not None:
        raise AssertionError()


def test_fits_interp_compress_then_expand():
    """Test that we can interp/compress files"""
    # test compression and expansion
    fits_tools.compress(
        "tests/test_files/1904-66_AIT.fits", factor=7, outfile="tests/temp/test.fits"
    )
    fits_tools.expand("tests/temp/test.fits", outfile="tests/temp/test2.fits")
    # cleanup
    os.remove("tests/temp/test.fits")
    os.remove("tests/temp/test2.fits")


def test_write_fits():
    """Test that we can save a file by providing data and a header"""
    hdu = fits_tools.load_file_or_hdu("tests/test_files/1904-66_SIN.fits")
    header, data = hdu[0].header, hdu[0].data
    outname = "tests/temp/dlme.fits"
    fits_tools.write_fits(data, header, outname)
    if not os.path.exists(outname):
        raise AssertionError(f"Failed to write data to file {outname}")
    os.remove(outname)


def test_load_image_band_defaults():
    """Load an image using default values"""
    try:
        data, header = fits_tools.load_image_band("tests/test_files/1904-66_AIT.fits")
    except Exception as e:
        raise e
    if not isinstance(data, np.ndarray):
        raise AssertionError("Loaded data is not an np.ndarray object")
    if not isinstance(header, fits.Header):
        raise AssertionError("header is not a fits.hdu.Header object")
    return


def test_load_image_band_multi_bands():
    """
    Load an image in two bands
    Check that the adjacent bands have adjacent sky coords
    """
    try:
        fits_tools.load_image_band(None, band=(0, 0))
    except AegeanError:
        pass
    else:
        raise AssertionError("Tried to load a total of zero bands")

    try:
        fits_tools.load_image_band(None, band=(1, 1))
    except AegeanError:
        pass
    else:
        raise AssertionError("Tried to load an invalid band combination")

    data0, header0 = fits_tools.load_image_band(
        "tests/test_files/1904-66_SIN.fits", band=(0, 2)
    )
    data1, header1 = fits_tools.load_image_band(
        "tests/test_files/1904-66_SIN.fits", band=(1, 2)
    )
    # The bottom of data0 and top of data1 should be adjacent on the sky
    wcs0 = WCSHelper.from_header(header0)
    pos0 = wcs0.pix2sky((data0.shape[0], data0.shape[1] // 2))
    wcs1 = WCSHelper.from_header(header1)
    pos1 = wcs1.pix2sky((0, data1.shape[1] // 2))

    dist = gcd(*pos0, *pos1)
    if dist > np.hypot(header0["CDELT1"], header0["CDELT2"]) / 2:
        raise AssertionError("adjacent bands don't match up at edges")
    return


@pytest.mark.parametrize("shape", [(4,), (1, 4), (4, 1), (2, 3)])
def test_load_image_band_cube_index(shape):
    """The plane that is loaded is the one of that number, as they lie in the file"""
    count = int(np.prod(shape))
    # each plane holds its own number
    data = np.arange(count).reshape(*shape, 1, 1) * np.ones((6, 7))
    hdu = fits.PrimaryHDU(data.astype(np.float32))
    hdu.header["CRPIX2"] = 1.0
    hdu.writeto("cube.fits")
    for plane in range(count):
        for index in (plane, plane - count):
            loaded, _ = fits_tools.load_image_band("cube.fits", cube_index=index)
            if loaded.shape != (6, 7) or not np.all(loaded == plane):
                raise AssertionError(f"plane {index} was not loaded")
        # and so is a band of it
        loaded, _ = fits_tools.load_image_band("cube.fits", (1, 2), cube_index=plane)
        if loaded.shape != (3, 7) or not np.all(loaded == plane):
            raise AssertionError(f"a band of plane {plane} was not loaded")
    # the first plane is the one to use when none is asked for
    loaded, _ = fits_tools.load_image_band("cube.fits", cube_index=None)
    if not np.all(loaded == 0):
        raise AssertionError("the first plane was not loaded")
    with pytest.raises(IndexError):
        fits_tools.load_image_band("cube.fits", cube_index=count)


def test_load_image_band_refuses_five_axes():
    """An image of more than four axes is not one that the loader knows how to read"""
    with pytest.raises(Exception, match="Too many NAXIS: 5>4"):
        fits_tools.load_image_band("tests/test_files/small_5D.fits")


def test_load_image_band_hdu_index():
    return


def test_planes_of_a_2d_image():
    """
    An image of two axes has one plane, and no index before its rows. There is
    no plane to choose, so the number of a plane is ignored, as it was before
    the planes were counted
    """
    header = fits.PrimaryHDU(np.zeros((5, 7))).header
    if fits_tools.plane_shape(header) != ():
        raise AssertionError("a 2d image has no axes beyond the image")
    for plane in (0, None, -1, 1, 7):
        if fits_tools.plane_index(header, plane) != ():
            raise AssertionError(f"plane {plane} of a 2d image has an index")
    filename = "tests/test_files/1904-66_SIN.fits"
    if fits.getheader(filename)["NAXIS"] != 2:
        raise AssertionError("the test image is not a 2d image")
    expected, _ = fits_tools.load_image_band(filename)
    for plane in (None, 1, 7):
        loaded, _ = fits_tools.load_image_band(filename, cube_index=plane)
        if not np.array_equal(loaded, expected, equal_nan=True):
            raise AssertionError(f"the image was not loaded for plane {plane}")


def test_a_plane_of_one_is_not_a_2d_image():
    """An image with a third axis of length 1 has one plane, and no other"""
    header = fits.PrimaryHDU(np.zeros((1, 5, 7))).header
    if fits_tools.plane_index(header, 0) != (0,):
        raise AssertionError("the only plane is not at 0")
    with pytest.raises(IndexError):
        fits_tools.plane_index(header, 1)


@pytest.mark.parametrize("shape", [(4,), (1, 4), (4, 1), (2, 3)])
def test_planes_are_counted_as_they_lie_in_the_file(shape):
    """
    Plane k is the k-th image of the file, whichever of the axes beyond the
    first two it is along
    """
    count = int(np.prod(shape))
    # each plane holds its own number
    data = np.arange(count).reshape(*shape, 1, 1) * np.ones((5, 7))
    header = fits.PrimaryHDU(data).header
    if fits_tools.plane_shape(header) != shape:
        raise AssertionError(f"{fits_tools.plane_shape(header)} is not {shape}")
    for plane in range(count):
        index = fits_tools.plane_index(header, plane)
        if not np.all(data[index] == plane):
            raise AssertionError(f"plane {plane} is not at {index}")
        # counting back from the last plane
        if fits_tools.plane_index(header, plane - count) != index:
            raise AssertionError(f"plane {plane - count} is not plane {plane}")
    if fits_tools.plane_index(header, None) != fits_tools.plane_index(header, 0):
        raise AssertionError("None is not the first plane")
    for missing in (count, -count - 1):
        with pytest.raises(IndexError):
            fits_tools.plane_index(header, missing)


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
