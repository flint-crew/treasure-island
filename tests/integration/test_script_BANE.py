#! /usr/bin/env python
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from astropy.io import fits

from AegeanTools.BANE import filter_cube
from AegeanTools.CLI import BANE

image_SIN = "tests/test_files/1904-66_SIN.fits"
image_AIT = "tests/test_files/1904-66_AIT.fits"
tempfile = "dlme"


def test_help():
    sys.argv = [""]
    BANE.main()


def test_cite():
    sys.argv = ["", "--cite"]
    BANE.main()


def test_invalid_file():
    sys.argv = ["", tempfile]
    BANE.main()


def test_noclobber():
    sys.argv = ["", "--noclobber", image_SIN]
    BANE.main()


def test_run_BANE():
    sys.argv = ["", image_SIN]
    BANE.main()


def test_configfile():
    """Test that we can use a config file"""
    cfile = "BANE.ini"
    with open(cfile, "w") as config:
        config.write("cite = True")
    sys.argv = ["", "--config", cfile]
    try:
        BANE.main()
    finally:
        if os.path.exists(cfile):
            os.remove(cfile)


def run(monkeypatch, *arguments):
    """Run the program, and return what it exits with"""
    monkeypatch.setattr(sys, "argv", ["BANE", *arguments, "--cores", "2"])
    return BANE.main()


def maps(base):
    """The background and the noise that were written"""
    return [fits.getdata(f"{base}_{kind}.fits") for kind in ("bkg", "rms")]


@pytest.fixture
def cube():
    """A cube of three planes that differ, and its planes as images"""
    image = fits.getdata(image_SIN)
    planes = np.array([image * (k + 1) + k for k in range(3)], dtype=np.float32)
    fits.writeto("cube.fits", planes, fits.getheader(image_SIN))
    for index, plane in enumerate(planes):
        fits.writeto(f"plane{index}.fits", plane, fits.getheader(image_SIN))
    return planes


def test_a_cube_gives_cubes(cube, monkeypatch):
    """Without a slice, every plane of a cube is measured and the maps are cubes"""
    if run(monkeypatch, "cube.fits") != 0:
        raise AssertionError("BANE failed")
    found = maps("cube")
    for index in range(len(cube)):
        if run(monkeypatch, f"plane{index}.fits") != 0:
            raise AssertionError("BANE failed")
        for kind, whole, single in zip(["bkg", "rms"], found, maps(f"plane{index}")):
            if whole.shape != cube.shape:
                raise AssertionError(f"{kind} has the shape {whole.shape}")
            if not np.array_equal(whole[index], single, equal_nan=True):
                raise AssertionError(f"plane {index} of {kind} is wrong")


def test_a_slice_of_a_cube_gives_images(cube, monkeypatch):
    """With a slice, the maps are images of that plane, as they always were"""
    for index in range(len(cube)):
        if run(monkeypatch, "cube.fits", "--slice", str(index), "--out", "one") != 0:
            raise AssertionError("BANE failed")
        run(monkeypatch, f"plane{index}.fits")
        for kind, found, single in zip(
            ["bkg", "rms"], maps("one"), maps(f"plane{index}")
        ):
            if found.ndim != 2:
                raise AssertionError(f"{kind} has the shape {found.shape}")
            if not np.array_equal(found, single, equal_nan=True):
                raise AssertionError(f"{kind} of slice {index} is wrong")


def test_a_slice_of_a_2d_image_is_ignored(cube, monkeypatch):
    """An image of two axes is measured whatever the slice, as it always was"""
    if run(monkeypatch, "plane1.fits", "--slice", "2", "--out", "sliced") != 0:
        raise AssertionError("BANE failed")
    run(monkeypatch, "plane1.fits")
    for kind, found, expected in zip(["bkg", "rms"], maps("sliced"), maps("plane1")):
        if not np.array_equal(found, expected, equal_nan=True):
            raise AssertionError(f"{kind} is wrong with a slice")


def test_a_negative_slice_is_refused(cube, monkeypatch, capsys):
    """A slice counts from 0: a negative one is an error of the command line"""
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, "cube.fits", "--slice", "-1", "--out", "negative")
    if stopped.value.code != 2:
        raise AssertionError(f"BANE exited with {stopped.value.code}")
    if "--slice must be 0 or more" not in capsys.readouterr().err:
        raise AssertionError("the error does not say what is wrong")
    if os.path.exists("negative_bkg.fits") or os.path.exists("negative_rms.fits"):
        raise AssertionError("maps were written for a negative slice")


@pytest.mark.parametrize("name", ["small.fits", "small_3D.fits", "small_4D.fits"])
def test_one_plane_gives_images(name, monkeypatch):
    """An input of one plane gives images, whatever axes it has"""
    shape = fits.getdata("tests/test_files/" + name).shape
    if run(monkeypatch, "tests/test_files/" + name, "--out", "out") != 0:
        raise AssertionError("BANE failed")
    for found in maps("out"):
        if found.shape != shape[-2:]:
            raise AssertionError(f"an input of {shape} gave maps of {found.shape}")


def test_the_options_reach_the_cube(cube, monkeypatch):
    """The grid, the box, the mask and the name are used for a cube too"""
    options = ["--grid", "8", "8", "--box", "40", "40", "--nomask", "--out", "named"]
    if run(monkeypatch, "cube.fits", *options) != 0:
        raise AssertionError("BANE failed")
    expected = filter_cube("cube.fits", "direct", (8, 8), (40, 40), cores=2, mask=False)
    for found, name in zip(maps("named"), expected):
        if not np.array_equal(found, fits.getdata(name), equal_nan=True):
            raise AssertionError(f"the options did not give {name}")
    # and they matter: the maps differ from those of the defaults
    run(monkeypatch, "cube.fits")
    for found, default in zip(maps("named"), maps("cube")):
        if np.array_equal(found, default, equal_nan=True):
            raise AssertionError("the options made no difference")


def test_compress_needs_a_slice(cube, monkeypatch):
    """Maps of a whole cube cannot be compressed, those of one plane can"""
    if run(monkeypatch, "cube.fits", "--compress") != 1:
        raise AssertionError("BANE did not refuse to compress a cube")
    if os.path.exists("cube_bkg.fits") or os.path.exists("cube_rms.fits"):
        raise AssertionError("maps were written")
    if run(monkeypatch, "cube.fits", "--compress", "--slice", "2") != 0:
        raise AssertionError("BANE failed")
    for kind in ("bkg", "rms"):
        if "BN_CFAC" not in fits.getheader(f"cube_{kind}.fits"):
            raise AssertionError(f"{kind} is not compressed")


def test_noclobber_keeps_the_cubes(cube, monkeypatch):
    """Cubes that exist are not replaced when that is asked"""
    run(monkeypatch, "cube.fits")
    before = [open(f"cube_{kind}.fits", "rb").read() for kind in ("bkg", "rms")]
    if run(monkeypatch, "cube.fits", "--noclobber", "--grid", "8", "8") != 1:
        raise AssertionError("BANE ran over maps that exist")
    if [open(f"cube_{kind}.fits", "rb").read() for kind in ("bkg", "rms")] != before:
        raise AssertionError("the maps were replaced")


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
