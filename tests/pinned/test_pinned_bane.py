"""
The background and noise maps that BANE and BANE_fft make from a test image,
compared with those in ``tests/pinned/reference``. See ``tests/pinning.py`` for
what this is for and how to update them.

The references have every 8th pixel of the maps, which keeps them small and as
text. They are not at the points of BANE's grid, so that they are of pixels that
are interpolated.
"""

from __future__ import annotations

import shutil
import sys

import numpy as np
import pytest
from astropy.io import fits

import pinning
from AegeanTools import BANE_fft
from AegeanTools.CLI import BANE

pytestmark = pytest.mark.pinned

REAL = "tests/test_files/1904-66_SIN.fits"
SAMPLE = (slice(3, None, 8), slice(5, None, 8))


def check_maps(name, base, update_pinned):
    bkg, rms = fits.getdata(f"{base}_bkg.fits"), fits.getdata(f"{base}_rms.fits")
    if not np.any(np.isfinite(rms[SAMPLE])):
        raise AssertionError("the noise map is blank")
    # the background is close to zero, so it is compared with the noise
    atol = pinning.RELATIVE_TOLERANCE * float(np.nanmedian(rms))
    pinning.check_array(bkg[SAMPLE], f"{name}_bkg", update_pinned, atol=atol)
    pinning.check_array(rms[SAMPLE], f"{name}_rms", update_pinned, atol=atol)


@pytest.mark.parametrize(
    "name, arguments",
    [
        # the grid and the box that BANE chooses from the beam
        ("bane_real", []),
        ("bane_grid_box", ["--grid", "8", "8", "--box", "40", "40"]),
    ],
)
def test_bane(name, arguments, update_pinned, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["BANE", REAL, "--out", "out", "--cores", "2", *arguments]
    )
    if BANE.main() != 0:
        raise AssertionError("BANE failed")
    check_maps(name, "out", update_pinned)


def test_bane_fft(update_pinned, monkeypatch):
    # its maps are written next to the image, where there are others already
    shutil.copy(REAL, "image.fits")
    monkeypatch.setattr(sys, "argv", ["BANE_fft", "image.fits"])
    if BANE_fft.cli() != 0:
        raise AssertionError("BANE_fft failed")
    check_maps("bane_fft", "image", update_pinned)
