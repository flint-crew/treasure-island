#! /usr/bin/env python
"""
Test BANE.py
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator

from AegeanTools import BANE, __version__

__author__ = "Paul Hancock"


def test_sigmaclip():
    """Test the sigmaclipping"""
    # normal usage case
    data = np.ones(100)
    if not BANE.sigmaclip(data, 3, 4, reps=4)[0] == 1.0:
        raise AssertionError()

    data[13] = np.nan
    if not BANE.sigmaclip(data, 3, 4, reps=4)[0] == 1.0:
        raise AssertionError()

    # test empty list
    if not np.isnan(BANE.sigmaclip(np.array([]), 0, 3)[0]):
        raise AssertionError()


def simple_sigmaclip(arr, lo, hi, reps=10):
    """A simple but slow version of sigma clipping, to compare with"""
    arr = arr[np.isfinite(arr)]
    if len(arr) < 1:
        return np.nan, np.nan
    mean, std = np.mean(arr), np.std(arr)
    for _ in range(reps):
        clipped = arr[(arr > mean - std * lo) & (arr < mean + std * hi)]
        if len(clipped) < 1 or len(clipped) == len(arr):
            break
        arr = clipped
        mean, std = np.mean(arr), np.std(arr)
    return mean, std


def test_clip_box():
    """Test that clipping within a box agrees with the simple version"""
    rng = np.random.default_rng(0)
    image = rng.normal(size=(60, 70))
    sources = image + 50 * (rng.random(image.shape) > 0.97)
    blanks = np.where(rng.random(image.shape) > 0.5, np.nan, sources)
    infinite = np.where(rng.random(image.shape) > 0.9, np.inf, blanks)
    images = {
        "noise": image,
        "sources": sources,
        "blanks": blanks,
        "infinite": np.where(rng.random(image.shape) > 0.9, -np.inf, infinite),
        "tiny values": sources * 1e-9,
        "large offset": sources + 1e6,
        "skewed": np.exp(2 * image),
        "constant": np.full(image.shape, 0.1),
        "all blank": np.full(image.shape, np.nan),
        "one pixel": np.where(np.arange(70) == 30, 5.0, np.nan) * np.ones((60, 1)),
    }
    boxes = [(0, 60, 0, 70), (10, 40, 25, 33), (5, 6, 0, 70), (59, 60, 69, 70)]
    boxes += [(20, 20, 0, 70), (0, 60, 30, 30)]  # these are empty
    for name, data in images.items():
        for box in boxes:
            for lo, hi, reps in [(3, 3, 10), (2, 4, 10), (1.5, 1.5, 2), (3, 3, 0)]:
                found = BANE.clip_box(data, *box, float(lo), float(hi), reps)
                pixels = data[box[0] : box[1], box[2] : box[3]]
                expected = simple_sigmaclip(pixels, lo, hi, reps)
                scale = np.nanmax(np.abs([1e-300, *expected]))
                if not np.allclose(
                    found, expected, rtol=1e-9, atol=1e-12 * scale, equal_nan=True
                ):
                    raise AssertionError(f"{name} {box}: {found} != {expected}")


def test_filter_image():
    """Test filter image"""
    # data = np.random.random((30, 30), dtype=np.float32)
    fname = "tests/test_files/1904-66_SIN.fits"
    outbase = "dlme"
    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    # hdu = fits.getheader(fname)
    # shape = hdu[0]['NAXIS1'], hdu[0]['NAXIS2']
    BANE.filter_image(
        fname, step_size=(10, 10), box_size=(100, 100), cores=2, out_base=outbase
    )
    if not os.path.exists(rms):
        raise AssertionError()

    os.remove(rms)
    if not os.path.exists(bkg):
        raise AssertionError()

    os.remove(bkg)
    BANE.filter_image(fname, cores=2, out_base=outbase, twopass=True, compressed=True)
    if not os.path.exists(rms):
        raise AssertionError()

    os.remove(rms)
    if not os.path.exists(bkg):
        raise AssertionError()

    os.remove(bkg)


def test_ND_images():
    """Test that ND images are treated correctly"""
    fbase = "tests/test_files/small_{0}D.fits"
    outbase = "dlme"
    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    # this should work just fine, but trigger different NAXIS checks
    for fname in [fbase.format(n) for n in [3, 4]]:
        BANE.filter_image(fname, out_base=outbase)
        os.remove(rms)
        os.remove(bkg)

    fname = fbase.format(5)
    try:
        BANE.filter_image(fname, out_base=outbase)
    except Exception:
        pass
    else:
        raise AssertionError("BANE failed on 5d image in unexpected way")


def test_slice():
    """
    Test the BANE will give correct results when run with the slice option
    """
    fname = "tests/test_files/1904-66_SIN_3d.fits"
    cube = fits.getdata(fname)
    for index in [0, 1, 2]:
        found = BANE.filter_image(fname, out_base=None, cube_index=index)
        # the maps must be the same as those of an image of only this slice
        fits.writeto("slice.fits", cube[index], fits.getheader(fname), overwrite=True)
        expected = BANE.filter_image("slice.fits", out_base=None)
        os.remove("slice.fits")
        if not np.array_equal(found, expected, equal_nan=True):
            raise AssertionError(f"the maps are wrong for cube_index={index}")

    # die niecely when using an invalid cube_index
    try:
        BANE.filter_image(fname, out_base=None, cube_index=3)
    except Exception:
        raise AssertionError("BANE didn't die safely with cube_index=3")


# the axes beyond the image, as numpy has them: a cube, a cube with a stokes
# axis before and after its channels, and two stokes of three channels
LAYOUTS = [(3,), (1, 3), (3, 1), (2, 3)]


def make_cube(shape):
    """Make a cube whose planes differ in noise, background and blank pixels"""
    image = make_image(60, 70)
    planes = [np.roll(image, 5 * k, axis=1) * (k + 1) + 3 * k for k in range(6)]
    count = int(np.prod(shape))
    return np.array(planes[:count], dtype=np.float32).reshape(*shape, 60, 70)


@pytest.mark.parametrize("shape", LAYOUTS)
def test_slice_counts_planes_over_all_the_axes(shape):
    """
    The slice is the number of the plane as the planes lie in the file,
    whichever of the axes beyond the image they are along
    """
    cube = make_cube(shape)
    fits.writeto("cube.fits", cube)
    planes = cube.reshape(-1, 60, 70)
    for index, plane in enumerate(planes):
        fits.writeto("plane.fits", plane, overwrite=True)
        expected = BANE.filter_image("plane.fits", None, (8, 8), (40, 40), cores=2)
        found = BANE.filter_image(
            "cube.fits", None, (8, 8), (40, 40), cores=2, cube_index=index
        )
        if found is None:
            raise AssertionError(f"plane {index} was not measured")
        if not np.array_equal(found, expected, equal_nan=True):
            raise AssertionError(f"the maps are wrong for plane {index}")
    # there is no plane after the last
    if BANE.filter_image("cube.fits", None, cube_index=len(planes)) is not None:
        raise AssertionError("a plane beyond the last was measured")


def test_compressed_maps():
    """The compressed files must contain the values of the maps at the grid points"""
    fname = "tests/test_files/1904-66_SIN.fits"
    maps = BANE.filter_image(fname, "dlme", step_size=(8, 8), compressed=True)
    for name, expected in zip(["bkg", "rms"], maps):
        # the last row and column are copies of the edges of the map
        found = fits.getdata(f"dlme_{name}.fits")[:-1, :-1]
        os.remove(f"dlme_{name}.fits")
        if not np.allclose(found, expected[::8, ::8], equal_nan=True):
            raise AssertionError(f"the compressed {name} map is wrong")


def test_version_in_header():
    """The maps must say which version of the package made them"""
    BANE.filter_image("tests/test_files/1904-66_SIN.fits", "dlme")
    for name in ["bkg", "rms"]:
        history = fits.getheader(f"dlme_{name}.fits")["HISTORY"]
        os.remove(f"dlme_{name}.fits")
        if history[-1] != f"BANE {__version__}":
            raise AssertionError(f"wrong version in the header: {history[-1]}")


def test_quantitative():
    """Test that the images are equal to a pre-calculated version"""
    fbase = "tests/test_files/1904-66_SIN"
    outbase = "dlme"
    BANE.filter_image(fbase + ".fits", out_base=outbase, cores=2)

    rms = outbase + "_rms.fits"
    bkg = outbase + "_bkg.fits"
    ref_rms = fbase + "_rms.fits"
    ref_bkg = fbase + "_bkg.fits"

    r1 = fits.getdata(rms)
    r2 = fits.getdata(ref_rms)
    b1 = fits.getdata(bkg)
    b2 = fits.getdata(ref_bkg)
    os.remove(rms)
    os.remove(bkg)
    if not np.allclose(r1, r2, atol=0.01, equal_nan=True):
        raise AssertionError(f"rms is wrong {np.nanmax(np.abs(r1 - r2))}")

    if not np.allclose(b1, b2, atol=0.01, equal_nan=True):
        raise AssertionError(f"bkg is wrong {np.nanmax(np.abs(b1 - b2))}")

    return


def test_BSCALE():
    """Test that BSCALE present and not 1.0 is handled properly"""
    fbase = "tests/test_files/1904-66_SIN"
    outbase = "dlme"
    hdu = fits.open(fbase + ".fits")
    hdu[0].header["BSCALE"] = 1.0
    hdu.writeto("dlme.fits")
    try:
        BANE.filter_image(outbase + ".fits", out_base=outbase, cores=1)
    except ValueError:
        raise AssertionError("BSCALE=1.0 causes crash")
    finally:
        os.remove("dlme.fits")

    hdu[0].header["BSCALE"] = 2.0
    hdu.writeto("dlme.fits")
    try:
        BANE.filter_image(outbase + ".fits", out_base=outbase, cores=1)
    except ValueError:
        raise AssertionError("BSCALE=2.0 causes crash")
    finally:
        os.remove("dlme.fits")
    return


def simple_bane(data, step, box):
    """A simple but slow version of BANE, to compare with"""
    data = data.astype(np.float64)
    ny, nx = data.shape
    rows = [*range(0, ny, step[0]), ny]
    cols = [*range(0, nx, step[1]), nx]
    maps = []
    for stat in [0, 1]:
        vals = np.empty((len(rows), len(cols)))
        for i, y in enumerate(rows):
            for j, x in enumerate(cols):
                pixels = data[
                    max(0, y - box[0] // 2) : min(ny - 1, y + box[0] // 2),
                    max(0, x - box[1] // 2) : min(nx - 1, x + box[1] // 2),
                ]
                vals[i, j] = simple_sigmaclip(pixels, 3, 3)[stat]
        image = RegularGridInterpolator((rows, cols), vals)(tuple(np.indices((ny, nx))))
        maps.append(image)
        if stat == 0:
            data -= image
    for image in maps:
        image[~np.isfinite(data)] = np.nan
    return maps


def make_image(ny, nx):
    """Make an image with noise, a background, bright pixels, and blank pixels"""
    rng = np.random.default_rng(0)
    y, x = np.indices((ny, nx))
    data = rng.normal(size=(ny, nx)) + 2 + np.sin(y / 15) * np.cos(x / 20)
    data[rng.random((ny, nx)) > 0.99] += 50
    data[np.hypot(y / ny - 0.5, x / nx - 0.5) > 0.6] = np.nan
    return data.astype(np.float32)


def test_filter_grid():
    """Test that the maps agree with the simple version, for any number of cores"""
    for shape, step, box in [
        ((90, 100), (8, 8), (40, 40)),
        ((103, 41), (7, 7), (35, 35)),
        ((60, 80), (8, 20), (50, 31)),  # not square
        ((64, 64), (16, 16), (300, 300)),  # a box larger than the image
        ((30, 30), (50, 50), (20, 20)),  # a grid larger than the image
        ((30, 30), (8, 8), (4, 4)),  # gaps between the boxes
        ((3, 80), (8, 8), (40, 40)),
        ((1, 50), (8, 8), (40, 40)),
    ]:
        data = make_image(*shape)
        fits.writeto("grid.fits", data, overwrite=True)
        expected = simple_bane(data, step, box)
        for cores in [1, 3, 50]:
            found = BANE.filter_grid("grid.fits", step, box, cores, shape)
            for name, a, b in zip(["bkg", "rms"], found, expected):
                if not np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True):
                    raise AssertionError(
                        f"{name} is wrong: {shape} {step} {box} {cores}"
                    )
    os.remove("grid.fits")


def test_scaled_images():
    """
    An image that is stored as scaled integers must give the same maps, both
    those returned and those written, as when it is stored as floats
    """
    data = make_image(90, 100)
    maps = {}
    for name in ["float", "scaled"]:
        hdu = fits.PrimaryHDU(data.copy())
        if name == "scaled":
            raw = np.where(np.isnan(data), -32768, (data - 100) / 0.01)
            hdu = fits.PrimaryHDU(raw.astype(np.int16))
            hdu.header.update(BSCALE=0.01, BZERO=100.0, BLANK=-32768)
        hdu.writeto(f"{name}.fits", overwrite=True)
        returned = BANE.filter_image(
            f"{name}.fits", name, step_size=(8, 8), box_size=(40, 40), cores=2
        )
        written = [fits.getdata(f"{name}_{m}.fits") for m in ["bkg", "rms"]]
        maps[name] = [*returned, *written]
        for f in [name, name + "_bkg", name + "_rms"]:
            os.remove(f + ".fits")
    for a, b in zip(maps["float"], maps["scaled"]):
        # the integers are in steps of 0.01
        if not np.allclose(a, b, atol=0.02, equal_nan=True):
            raise AssertionError(f"differs by {np.nanmax(np.abs(a - b))}")


def test_errors_are_raised():
    """An error in one of the threads must be raised, and not cause a hang"""

    def fails(start, *args):
        if start > 0:
            raise ValueError("this box is broken")

    fits.writeto("broken.fits", make_image(60, 60), overwrite=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BANE, "clip_points", fails)
        with pytest.raises(ValueError, match="this box is broken"):
            BANE.filter_grid("broken.fits", (8, 8), (40, 40), 3, (60, 60))
    os.remove("broken.fits")


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
