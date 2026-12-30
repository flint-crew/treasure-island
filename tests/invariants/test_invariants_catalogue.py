"""
Properties that every catalogue has, whatever method made it: the ranges of the
columns, what an unknown uncertainty looks like, how the rows are identified, and
what the tables that are written contain.
"""

from __future__ import annotations

import functools
import os
import uuid

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import simulate
from AegeanTools import catalogs, flags
from AegeanTools import source_finder as sf
from AegeanTools.angle_tools import dec2dms, dec2hms
from AegeanTools.models import ComponentSource, IslandSource, classify_catalog

pytestmark = pytest.mark.invariant

FILES = "tests/test_files/"
ERRORS = [
    "err_ra",
    "err_dec",
    "err_peak_flux",
    "err_int_flux",
    "err_a",
    "err_b",
    "err_pa",
]
ALL_FLAGS = (
    flags.FITERRSMALL
    | flags.FITERR
    | flags.FIXED2PSF
    | flags.FIXEDCIRCULAR
    | flags.NOTFIT
    | flags.WCSERR
    | flags.PRIORIZED
)
BLIND = ["real", "peaks", "psf", "pairs"]
PRIORIZED = ["priorized 1", "priorized 2", "priorized 3"]


@functools.cache
def catalogue(name):
    """
    The components and islands of one of the catalogues, which is only made once.
    The tests must not change the sources.
    """
    real = FILES + "1904-66_SIN.fits"
    aux = dict(
        rmsin=FILES + "1904-66_SIN_rms.fits", bkgin=FILES + "1904-66_SIN_bkg.fits"
    )
    if name in ("real", "peaks"):
        # a real image, with its islands and the negative sources. With the
        # peaks as the only guess of an island more of them are not fitted
        sources = sf.SourceFinder().find_sources_in_image(
            real,
            doislandflux=True,
            nonegative=False,
            cores=1,
            progress=False,
            initialisers=("peaks",) if name == "peaks" else None,
            **aux,
        )
    elif name == "psf":
        # a psf that changes over the image
        synthetic = FILES + "synthetic_test"
        sources = sf.SourceFinder().find_sources_in_image(
            synthetic + ".fits",
            rmsin=synthetic + "_rms.fits",
            bkgin=synthetic + "_bkg.fits",
            imgpsf=synthetic + "_psf.fits",
            doislandflux=True,
            cores=1,
            progress=False,
        )
    elif name == "pairs":
        # islands of two components
        half = simulate.BEAM / 2
        point = (20.0, simulate.BEAM, simulate.BEAM, 0.0)
        sim = simulate.simulate(
            ((0.0, -half, *point), (0.0, half, *point)), noise="model", n=6
        )
        sources = simulate.find(sim.filename, doislandflux=True)
        os.remove(sim.filename)
    else:
        stage = int(name.split()[-1])
        sources = sf.SourceFinder().priorized_fit_islands(
            real,
            catalogue=FILES + "1904_comp.fits",
            stage=stage,
            # Fitting the shapes of regrouped components takes 20 s here
            # rather than 0.1 s, so only the first two stages regroup
            doregroup=stage < 3,
            progress=False,
            **aux,
        )
    components, islands, _ = classify_catalog(sources)
    return tuple(components), tuple(islands)


def fail_if(wrong, message):
    if wrong:
        raise AssertionError(f"{message}: {wrong[:5]} ({len(wrong)} sources)")


@pytest.mark.parametrize("name", BLIND + PRIORIZED)
def test_ranges(name):
    components, _ = catalogue(name)
    if len(components) < 20:
        raise AssertionError(f"only {len(components)} components")
    fail_if(
        [repr(s) for s in components if not s.a >= s.b > 0], "a >= b > 0 is not true"
    )
    fail_if(
        [s.pa for s in components if not -90 < s.pa <= 90], "pa is not in (-90, 90]"
    )
    fail_if([s.ra for s in components if not 0 <= s.ra < 360], "ra is not in [0, 360)")
    fail_if(
        [s.dec for s in components if not -90 <= s.dec <= 90], "dec is not in [-90, 90]"
    )
    # also for a source at the edge of the image, whose own pixel is blank
    fail_if(
        [s.local_rms for s in components if not s.local_rms > 0], "local_rms is not > 0"
    )
    fail_if(
        [s.background for s in components if not np.isfinite(s.background)],
        "background is blank",
    )
    fail_if(
        [s.flags for s in components if s.flags < 0 or s.flags & ~ALL_FLAGS],
        "flags that are not in AegeanTools.flags",
    )
    # the psf is not ordered as a >= b: it is the beam at the source, which a
    # projection can stretch along either axis
    fail_if(
        [(s.psf_a, s.psf_b) for s in components if not (s.psf_a > 0 and s.psf_b > 0)],
        "psf_a and psf_b are not > 0",
    )
    measured = [s for s in components if np.isfinite(s.peak_flux)]
    fail_if(
        [
            (s.peak_flux, s.int_flux)
            for s in measured
            if not s.peak_flux * s.int_flux > 0
        ],
        "peak_flux and int_flux do not have the same sign",
    )


@pytest.mark.parametrize("name", BLIND + PRIORIZED)
def test_uncertainties_are_positive_or_minus_one(name):
    components, _ = catalogue(name)
    for column in ERRORS:
        values = [getattr(s, column) for s in components]
        fail_if(
            [v for v in values if not (v > 0 or v == -1)], f"{column} is not > 0 or -1"
        )


def test_unknown_uncertainties_are_flagged():
    """
    An uncertainty of -1 means that it is not known, and the flags say why. The
    uncertainties that a priorized fit does not make are those of the input
    catalogue, so this is only true of a blind catalogue. The real image has
    sources that were not fitted, and others whose shape was not: most of them
    when the peaks are the only guess of an island.
    """
    components = catalogue("real")[0] + catalogue("peaks")[0]
    unfitted = flags.NOTFIT | flags.FITERR
    if sum(1 for s in components if s.flags & unfitted) < 5:
        raise AssertionError(
            "there are not enough sources that were not fitted to test"
        )
    if sum(1 for s in components if s.err_a == -1 and s.err_peak_flux > 0) < 5:
        raise AssertionError(
            "there are not enough sources without a fitted shape to test"
        )
    fail_if(
        [
            repr(s)
            for s in components
            if s.flags & unfitted and any(getattr(s, column) != -1 for column in ERRORS)
        ],
        "not fitted, but with an uncertainty",
    )
    fail_if(
        [
            repr(s)
            for s in components
            if s.err_peak_flux == -1 and not s.flags & (unfitted | flags.WCSERR)
        ],
        "no uncertainty of the peak flux, and no flag that says why",
    )
    fail_if(
        [
            repr(s)
            for s in components
            if s.err_a == -1
            and not s.flags & (unfitted | flags.WCSERR | flags.FIXED2PSF)
        ],
        "no uncertainty of the shape, and no flag that says why",
    )


def check_island_and_source(components):
    ids = [(s.island, s.source) for s in components]
    if len(set(ids)) != len(ids):
        raise AssertionError(
            f"(island, source) is not unique: {len(ids) - len(set(ids))} are repeated"
        )


def test_identifiers_of_many_priorized_islands():
    """
    The islands are fitted in batches of 20, and their numbers go on from one
    batch to the next
    """
    # this catalogue is fitted without regrouping, so it has more than 20 islands
    components, _ = catalogue("priorized 3")
    if len(components) < 40:
        raise AssertionError(f"only {len(components)} components")
    check_island_and_source(components)
    islands = sorted({s.island for s in components})
    if len(islands) <= 20:
        raise AssertionError(f"only {len(islands)} islands, which is one batch")


@pytest.mark.parametrize("name", BLIND + PRIORIZED)
def test_identifiers(name):
    components, _ = catalogue(name)
    check_island_and_source(components)
    if len({s.uuid for s in components}) != len(components):
        raise AssertionError("uuid is not unique")
    fail_if(
        [s.uuid for s in components if str(uuid.UUID(s.uuid)) != s.uuid], "not a uuid"
    )
    if name in BLIND:
        # the components of an island are numbered from zero
        for island in {s.island for s in components}:
            numbers = sorted(s.source for s in components if s.island == island)
            if numbers != list(range(len(numbers))):
                raise AssertionError(f"island {island} has components {numbers}")


@pytest.mark.parametrize("name", BLIND + PRIORIZED)
def test_position_strings(name):
    components, islands = catalogue(name)
    fail_if(
        [
            (s.ra, s.ra_str, s.dec, s.dec_str)
            for s in components + islands
            if s.ra_str != dec2hms(s.ra) or s.dec_str != dec2dms(s.dec)
        ],
        "ra_str and dec_str are not ra and dec",
    )


@pytest.mark.parametrize("name", BLIND)
def test_islands(name):
    components, islands = catalogue(name)
    numbers = [i.island for i in islands]
    if len(set(numbers)) != len(numbers):
        raise AssertionError("island is not unique")
    if {s.island for s in components} != set(numbers):
        raise AssertionError("the components and the islands are of different islands")
    for island in islands:
        count = sum(1 for s in components if s.island == island.island)
        if island.components != count:
            raise AssertionError(
                f"island {island.island} says {island.components} components, has {count}"
            )
    fail_if([i.pixels for i in islands if not i.pixels > 0], "pixels is not > 0")
    if name == "pairs" and not any(i.components == 2 for i in islands):
        raise AssertionError("there are no islands of two components")


def test_background_and_noise_of_a_component():
    """
    background and local_rms are the values of the maps at the pixel that is
    nearest to the component, within the box of its island. Where that pixel is
    blank, they are those of the nearest pixel of the box that is not
    """
    components, islands = catalogue("real")
    rms = fits.getdata(FILES + "1904-66_SIN_rms.fits")
    bkg = fits.getdata(FILES + "1904-66_SIN_bkg.fits")
    wcs = WCS(fits.getheader(FILES + "1904-66_SIN.fits")).celestial
    cols, rows = wcs.all_world2pix([[s.ra, s.dec] for s in components], 0).T
    # the first and the last row, then the first and the last column, of an island
    boxes = {i.island: i.extent for i in islands}

    checked, on_blank, wrong = 0, 0, []
    for s, row, col in zip(components, rows, cols):
        # rounding decides for a component that is on the border of two pixels
        if min(abs(row % 1 - 0.5), abs(col % 1 - 0.5)) < 0.01:
            continue
        first_row, end_row, first_col, end_col = boxes[s.island]
        i = int(np.clip(np.rint(row), first_row, end_row - 1))
        j = int(np.clip(np.rint(col), first_col, end_col - 1))
        pixels = [(i, j)]
        if not np.isfinite(rms[i, j]):
            on_blank += 1
            box = np.s_[first_row:end_row, first_col:end_col]
            filled = np.argwhere(np.isfinite(rms[box])) + (first_row, first_col)
            distance = np.hypot(filled[:, 0] - row, filled[:, 1] - col)
            # more than one pixel can be the nearest
            pixels = [tuple(p) for p in filled[distance < distance.min() + 1e-3]]
        checked += 1
        if not any(s.local_rms == rms[p] and s.background == bkg[p] for p in pixels):
            wrong.append((s.island, s.source))
    if checked < 40 or on_blank < 1:
        raise AssertionError(
            f"{checked} components were checked, {on_blank} of them on a blank pixel"
        )
    fail_if(wrong, "background or local_rms is not that of the nearest pixel")


@pytest.mark.parametrize("name", PRIORIZED)
def test_priorized_keeps_the_identity_of_the_input(name):
    components, _ = catalogue(name)
    given = {str(u).strip() for u in Table.read(FILES + "1904_comp.fits")["uuid"]}
    fail_if(
        [s.uuid for s in components if s.uuid not in given], "uuid is not in the input"
    )
    fail_if(
        [repr(s) for s in components if not s.flags & flags.PRIORIZED],
        "not flagged PRIORIZED",
    )


@pytest.mark.parametrize("extension", ["csv", "tab", "vot", "fits"])
def test_columns_of_the_tables(extension):
    """The tables have the columns of the sources, in the same order"""
    components, islands = catalogue("real")
    catalogs.save_catalog("out." + extension, list(components + islands))
    for kind, sources in (("comp", components), ("isle", islands)):
        table = catalogs.load_table(f"out_{kind}.{extension}")
        if table.colnames != sources[0].names:
            raise AssertionError(f"the {kind} table has columns {table.colnames}")
        if len(table) != len(sources):
            raise AssertionError(f"the {kind} table has {len(table)} rows")
        for column in ["island", "flags"]:
            if not np.array_equal(table[column], [getattr(s, column) for s in sources]):
                raise AssertionError(
                    f"{column} of the {kind} table is not what was written"
                )


def position_error(extension):
    """The largest change in ra from writing a table, in arcsec"""
    components, _ = catalogue("real")
    catalogs.save_catalog("out." + extension, list(components))
    table = catalogs.load_table(f"out_comp.{extension}")
    return 3600 * np.max(
        np.abs(np.asarray(table["ra"], dtype=float) - [s.ra for s in components])
    )


@pytest.mark.parametrize("extension", ["csv", "tab", "vot", "fits"])
def test_positions_of_the_tables(extension):
    """The positions in the tables are those that were measured"""
    if position_error(extension) > 1e-6:
        raise AssertionError(f"ra changes by {position_error(extension):.2g} arcsec")


def test_names_of_the_columns():
    """The names that the tables are written with, which other programs read"""
    expected = [
        "island",
        "source",
        "background",
        "local_rms",
        "ra_str",
        "dec_str",
        "ra",
        "err_ra",
        "dec",
        "err_dec",
        "peak_flux",
        "err_peak_flux",
        "int_flux",
        "err_int_flux",
        "a",
        "err_a",
        "b",
        "err_b",
        "pa",
        "err_pa",
        "flags",
        "residual_mean",
        "residual_std",
        "uuid",
        "psf_a",
        "psf_b",
        "psf_pa",
    ]
    if ComponentSource.names != expected:
        raise AssertionError(f"the columns of a component are {ComponentSource.names}")
    expected = [
        "island",
        "components",
        "background",
        "local_rms",
        "ra_str",
        "dec_str",
        "ra",
        "dec",
        "peak_flux",
        "int_flux",
        "err_int_flux",
        "eta",
        "x_width",
        "y_width",
        "max_angular_size",
        "pa",
        "pixels",
        "area",
        "beam_area",
        "flags",
        "uuid",
    ]
    if IslandSource.names != expected:
        raise AssertionError(f"the columns of an island are {IslandSource.names}")
