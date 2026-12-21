"""
The catalogues that aegean makes from the test images, compared with those in
``tests/pinned/reference``. See ``tests/pinning.py`` for what this is for and how
to update them.
"""

import os
import sys

import pytest
from astropy.table import Table

import pinning
from AegeanTools.CLI import aegean

pytestmark = pytest.mark.pinned

FILES = "tests/test_files/"
REAL = FILES + "1904-66_SIN.fits"
SYNTHETIC = FILES + "synthetic_test.fits"
MAPS = [
    "--background", FILES + "1904-66_SIN_bkg.fits", "--noise", FILES + "1904-66_SIN_rms.fits"
]
PRIORIZED = [REAL, "--autoload", "--input", FILES + "1904_comp.fits", "--priorized"]

# The arguments of each run. --autoload uses the background, noise, region and psf
# files that are next to the image
CASES = {
    # a real image, with its islands and the negative sources
    "blind_real": [REAL, *MAPS, "--island", "--negative"],
    # without the covariance of the pixels in the fit
    "blind_real_nocov": [REAL, *MAPS, "--island", "--negative", "--nocov"],
    # only the sources that are in a region
    "blind_region": [REAL, "--autoload"],
    # a constant background and noise
    "blind_synthetic": [SYNTHETIC, "--forcerms", "0.5", "--forcebkg", "0"],
    # a psf that changes over the image
    "blind_psf": [SYNTHETIC, "--autoload"],
    # one plane of a cube, with the background and noise from BANE
    "blind_cube_slice": [FILES + "1904-66_SIN_cube.fits", "--slice", "2"],
    # galactic coordinates, which renames the columns
    "blind_galactic": [FILES + "1904-66_SIN.lb.fits"],
    # the flux only, of regrouped components
    "priorized_1": [*PRIORIZED, "1"],
    # and the position
    "priorized_2": [*PRIORIZED, "2"],
    # and the shape. Regrouped components take 20 s to fit rather than 0.1 s
    "priorized_3": [*PRIORIZED, "3", "--noregroup"],
}


@pytest.mark.parametrize("name", CASES)
def test_catalogue(name, update_pinned, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["aegean", *CASES[name], "--table", "out.csv"])
    if aegean.main() != 0:
        raise AssertionError("aegean failed")

    components = Table.read("out_comp.csv", format="ascii.csv")
    pinning.check_table(components, f"{name}_comp", update_pinned)

    wants_islands = "--island" in CASES[name]
    if os.path.exists("out_isle.csv") != wants_islands:
        raise AssertionError("the table of islands is missing, or was not asked for")
    if wants_islands:
        islands = Table.read("out_isle.csv", format="ascii.csv")
        pinning.check_table(islands, f"{name}_isle", update_pinned, key=("island",))
