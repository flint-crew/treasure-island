#! /usr/bin/env python

from __future__ import annotations

import os
import sys

import pytest

from AegeanTools.CLI import aegean

image_SIN = "tests/test_files/1904-66_SIN.fits"
image_AIT = "tests/test_files/1904-66_AIT.fits"
tempfile = "dlme"


def test_help():
    sys.argv = [""]
    aegean.main()


def test_cite():
    sys.argv = ["", "--cite"]
    aegean.main()


def test_table_formats():
    sys.argv = ["", "--tformats"]
    aegean.main()


def test_versions():
    sys.argv = ["", "--versions"]
    aegean.main()


def test_invalid_image():
    sys.argv = ["", "none"]
    if not aegean.main():
        raise AssertionError("tried to run on invalid image")


def test_check_projection():
    sys.argv = ["", image_AIT, "--nopositive"]
    aegean.main()


def test_turn_on_find():
    sys.argv = ["", image_SIN, "--save"]
    aegean.main()


def test_debug():
    sys.argv = ["", "--debug", image_SIN, "--save"]
    aegean.main()


def test_beam():
    sys.argv = ["", image_SIN, "--save", "--beam", "1", "1", "0"]
    aegean.main()


def test_autoload():
    sys.argv = ["", image_SIN, "--autoload", "--save"]
    aegean.main()


def test_aux_images():
    for flag in ["--background", "--noise", "--psf", "--catpsf", "--region"]:
        sys.argv = ["", image_SIN, flag, "none", "--save"]
        aegean.main()


def test_a_negative_slice_is_refused(monkeypatch, capsys):
    """A slice counts from 0: a negative one is an error of the command line"""
    monkeypatch.setattr(sys, "argv", ["", image_SIN, "--slice", "-1"])
    with pytest.raises(SystemExit) as stopped:
        aegean.main()
    if stopped.value.code != 2:
        raise AssertionError(f"aegean exited with {stopped.value.code}")
    if "--slice must be 0 or more" not in capsys.readouterr().err:
        raise AssertionError("the error does not say what is wrong")


def test_find():
    sys.argv = ["", image_SIN, "--table", "test"]
    aegean.main()

    sys.argv = ["", image_SIN, "--out", "stdout"]
    aegean.main()

    sys.argv = ["", image_SIN, "--out", tempfile, "--blank"]
    aegean.main()
    os.remove(tempfile)


def test_fitcores(monkeypatch):
    """Other processes fit the islands, and the catalogue is the same one"""
    from astropy.table import Table

    from AegeanTools import _island_fit

    pools, batches = [], []
    process_pool = _island_fit.process_pool

    def recording(cores):
        """The pool of the program, which counts what it is given to do"""
        pool = process_pool(cores)
        submit = pool.submit

        def counting(*args, **kwargs):
            batches.append(args)
            return submit(*args, **kwargs)

        pool.submit = counting
        pools.append(cores)
        return pool

    monkeypatch.setattr(_island_fit, "process_pool", recording)
    tables = {}
    for cores in (1, 2):
        sys.argv = [
            "",
            image_SIN,
            "--autoload",
            "--island",
            "--negative",
            "--fitcores",
            str(cores),
            "--table",
            f"{tempfile}_{cores}.csv",
        ]
        aegean.main()
        tables[cores] = Table.read(f"{tempfile}_{cores}_comp.csv")
        for kind in ("comp", "isle"):
            os.remove(f"{tempfile}_{cores}_{kind}.csv")
    if pools != [2] or len(batches) < 1:
        raise AssertionError(
            f"the pools that were made: {pools}, and they fitted {len(batches)} batches"
        )
    one, two = tables[1], tables[2]
    if len(one) < 5 or len(one) != len(two):
        raise AssertionError(f"{len(one)} components with 1 process, {len(two)} with 2")
    for name in one.colnames:
        if name == "uuid":
            continue
        if one[name].dtype.kind == "f":
            same = all(
                abs(a - b) <= 1e-6 * abs(a) or (a != a and b != b)
                for a, b in zip(one[name], two[name])
            )
        else:
            same = list(one[name]) == list(two[name])
        if not same:
            raise AssertionError(f"{name} is not the same with 2 processes")


def test_a_slice_of_a_cube_with_the_cubes_of_BANE(monkeypatch):
    """
    BANE on a cube and then aegean on a slice of it: the maps that are found
    are cubes, and the catalogue is that of the plane as an image with its maps
    """
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    from AegeanTools.CLI import BANE

    image, header = fits.getdata(image_SIN), fits.getheader(image_SIN)
    # the planes differ by a little, so that the maps of the wrong plane give
    # another catalogue and not one island of everything
    planes = np.array([image * (1 + k / 20) for k in range(3)], dtype=np.float32)
    fits.writeto("cube.fits", planes, header)
    fits.writeto("plane.fits", planes[2], header)
    for name in ("cube", "plane"):
        monkeypatch.setattr(sys, "argv", ["BANE", f"{name}.fits", "--cores", "2"])
        if BANE.main() != 0:
            raise AssertionError("BANE failed")
    if fits.getdata("cube_rms.fits").shape != planes.shape:
        raise AssertionError("the maps of the cube are not cubes")

    for name, more in (("cube", ["--slice", "2"]), ("plane", [])):
        arguments = [f"{name}.fits", "--autoload", "--table", f"{name}.fits", *more]
        monkeypatch.setattr(sys, "argv", ["aegean", *arguments])
        if aegean.main() != 0:
            raise AssertionError("aegean failed")
    one, two = Table.read("plane_comp.fits"), Table.read("cube_comp.fits")
    if len(one) < 50 or len(one) != len(two):
        raise AssertionError(f"{len(one)} and {len(two)} sources")
    for name in one.colnames:
        if name == "uuid":
            continue
        if one[name].dtype.kind == "f":
            same = np.array_equal(one[name], two[name], equal_nan=True)
        else:
            same = list(one[name]) == list(two[name])
        if not same:
            raise AssertionError(f"{name} is not the same for the slice of the cube")


def test_fitcores_stays_at_one_with_debug(monkeypatch):
    """The other processes would log on their own, so --debug fits here"""
    from AegeanTools import _island_fit

    def no_pool(cores):
        raise AssertionError(f"a pool of {cores} processes was asked for")

    monkeypatch.setattr(_island_fit, "process_pool", no_pool)
    sys.argv = ["", image_SIN, "--autoload", "--debug", "--fitcores", "2"]
    aegean.main()


def test_priorized():
    sys.argv = ["", image_SIN, "--table", tempfile + ".fits"]
    aegean.main()

    sys.argv = ["", image_SIN, "--priorized", "1", "--ratio", "-1"]
    aegean.main()

    sys.argv = ["", image_SIN, "--priorized", "3", "--ratio", "0.8"]
    aegean.main()

    sys.argv = ["", image_SIN, "--priorized", "2", "--input", "none"]
    aegean.main()

    sys.argv = [
        "",
        image_SIN,
        "--priorized",
        "1",
        "--input",
        tempfile + "_comp.fits",
        "--out",
        "stdout",
        "--island",
    ]
    aegean.main()


def test_initialisers(monkeypatch, capsys, tmp_path):
    """
    --initialisers takes one list, separated by commas, wherever it is on the
    command line and in a configuration file
    """
    from astropy.table import Table

    maps = [
        "--background",
        "tests/test_files/1904-66_SIN_bkg.fits",
        "--noise",
        "tests/test_files/1904-66_SIN_rms.fits",
        "--cores",
        "1",
    ]
    names = "peaks,prominent,mixture"
    config = tmp_path / "aegean.ini"
    config.write_text(f"initialisers = {names}\n")

    def components(name, *arguments):
        table = tmp_path / f"{name}.csv"
        argv = ["", *arguments, *maps, "--table", str(table)]
        monkeypatch.setattr(sys, "argv", argv)
        if aegean.main() != 0:
            raise AssertionError(f"aegean failed with {arguments}")
        found = Table.read(tmp_path / f"{name}_comp.csv")
        return list(zip(found["island"], found["source"]))

    default = components("default", image_SIN)
    if components("peaks", "--initialisers", "peaks", image_SIN) != default:
        raise AssertionError("the peaks are not the default")
    before = components("before", "--initialisers", names, image_SIN)
    if before == default:
        raise AssertionError("the catalogue of every initialiser is the default one")
    if components("after", image_SIN, "--initialisers", names) != before:
        raise AssertionError("not the same after the image as before it")
    if components("config", image_SIN, "--config", str(config)) != before:
        raise AssertionError("not the same from a configuration file")

    # a name that is not known is an error of the command line
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["", image_SIN, "--initialisers", "peaks,summits"])
    with pytest.raises(SystemExit) as stopped:
        aegean.main()
    if stopped.value.code != 2:
        raise AssertionError(f"aegean exited with {stopped.value.code}")
    if "summits" not in capsys.readouterr().err:
        raise AssertionError("the error does not say what is wrong")


def test_configfile():
    cfile = "aegean.ini"
    try:
        with open(cfile, "w") as config:
            config.write("debug = False")
        sys.argv = ["", "--config", cfile]
        aegean.main()
    finally:
        if os.path.exists(cfile):
            os.remove(cfile)


if __name__ == "__main__":
    # introspect and run all the functions starting with 'test'
    for f in dir():
        if f.startswith("test"):
            print(f)
            globals()[f]()
