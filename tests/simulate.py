"""
Simulated images with known sources, and what aegean measures in them.

The truth tests check these measurements against what was put into the images,
and ``tests/pinned/test_pinned_truth_metrics.py`` records them all in one table.
Each case is only run once per session, and removes its image, which is several
megabytes, as pytest keeps the temporary directories of its last runs.
"""

from __future__ import annotations

import functools
import os
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from AegeanTools import source_finder as sf
from AegeanTools.models import ComponentSource

BEAM = 5.0  # FWHM of the beam, in pixels
PIXEL = 2.0  # size of a pixel, in arcsec
BEAM_SIGMA = BEAM / (2 * np.sqrt(2 * np.log(2)))

# The sigma of the gaussian that white noise is smoothed with, in pixels. The
# smoothed noise is correlated between pixels as a gaussian that is sqrt(2) wider.
SMOOTHING = {
    # no correlation between pixels, which is what --nocov assumes
    "white": None,
    # what the default mode assumes: it gives Cmatrix the beam narrowed by sqrt(2)
    "model": BEAM_SIGMA / 2,
    # correlated as the beam itself
    "beam": BEAM_SIGMA / np.sqrt(2),
}

# The extended source of the blind and priorized cases: peak in units of the rms,
# FWHM in pixels, position angle in degrees
EXTENDED = dict(peak=60.0, a=10.0, b=6.0, pa=20.0)
EXTENDED_TRUTH = dict(
    peak_flux=EXTENDED["peak"],
    # the area of the source in units of the area of the beam
    int_flux=EXTENDED["peak"] * EXTENDED["a"] * EXTENDED["b"] / BEAM**2,
    a=EXTENDED["a"] * PIXEL,
    b=EXTENDED["b"] * PIXEL,
    pa=EXTENDED["pa"],
)
COLUMNS = ["ra", "dec", "peak_flux", "int_flux", "a", "b", "pa"]

POINT_SNRS = (6, 7, 8, 10, 20)
PAIR_SNRS = (20, 60)
# in units of the beam. Two equal sources closer than 0.85 beams have one peak
PAIR_SEPARATIONS = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)
# Every way to guess the components of an island, where the default is the
# first alone: see AegeanTools._island_fit.INITIALISERS
EVERY_INITIALISER = ("peaks", "prominent", "mixture")
# the (peak, separation in beams) of the pairs that are also found with all of
# them: faint ones that have a maximum each, and ones that are closer than that
FAINT_PAIRS = ((8, 1.2), (10, 1.2))
INITIALISER_PAIRS = (*FAINT_PAIRS, (20, 0.8), (20, 1.0), (60, 0.6), (60, 0.8))
# and the (peak, major axis in beams) of single sources that are longer than
# the beam, and one beam wide, which must not be taken for two
LONG_SOURCES = ((8, 2.0), (10, 1.5))
NOISE_SEEDS = (11, 12, 13, 14)
NOISE_SIZE = 1200


class Simulation(NamedTuple):
    filename: str
    header: fits.Header
    # zero based (x, y) of every component, and of the middle of every group
    pixels: np.ndarray
    groups: np.ndarray
    # (ra, dec) of every component, in degrees
    sky: np.ndarray


def simulate(
    components=((0.0, 0.0, 60.0, 10.0, 6.0, 20.0),),
    noise="white",
    n=12,
    spacing=60,
    seed=1,
    size=None,
    filename="simulated.fits",
):
    """
    Make an image of n x n copies of a group of gaussian components, in noise
    with an rms of 1.

    Parameters
    ----------
    components : tuple
        (dy, dx, peak, a, b, pa) of each component of the group: the offset from
        the middle of the group in pixels, the peak in units of the rms, the FWHM
        in pixels and the position angle in degrees.
    noise : str
        How the noise is correlated between pixels, one of SMOOTHING.
    n, spacing : int
        The number of groups along each axis, and the pixels between them.
    seed : int
        Seed of the noise, and of where each group is within its pixel.
    size : int
        The size of the image in pixels, by default spacing * (n + 1).
    filename : str
        The file to write, in the current directory.

    Returns
    -------
    simulation : Simulation
    """
    if size is None:
        size = spacing * (n + 1)
    pix = PIXEL / 3600
    header = fits.Header()
    header.update(
        CTYPE1="RA---SIN",
        CRVAL1=180.0,
        CRPIX1=size / 2,
        CDELT1=-pix,
        CUNIT1="deg",
        CTYPE2="DEC--SIN",
        CRVAL2=0.0,
        CRPIX2=size / 2,
        CDELT2=pix,
        CUNIT2="deg",
        BMAJ=BEAM * pix,
        BMIN=BEAM * pix,
        BPA=0.0,
    )
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(size, size))
    if SMOOTHING[noise] is not None:
        image = gaussian_filter(image, SMOOTHING[noise], mode="wrap")
        image /= image.std()

    y, x = np.indices(image.shape)
    pixels, groups = [], []
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            yg, xg = spacing * np.array([i, j]) + rng.uniform(-0.5, 0.5, 2)
            groups.append((xg, yg))
            for dy, dx, peak, a, b, pa in components:
                y0, x0 = yg + dy, xg + dx
                cos, sin = np.cos(np.radians(pa)), np.sin(np.radians(pa))
                box = (
                    slice(int(y0) - 25, int(y0) + 26),
                    slice(int(x0) - 25, int(x0) + 26),
                )
                dy, dx = y[box] - y0, x[box] - x0
                major, minor = dy * cos - dx * sin, dy * sin + dx * cos
                image[box] += peak * np.exp(
                    -4 * np.log(2) * ((major / a) ** 2 + (minor / b) ** 2)
                )
                pixels.append((x0, y0))
    fits.writeto(filename, image, header, overwrite=True)

    pixels = np.array(pixels).reshape(-1, 2)
    sky = WCS(header).all_pix2world(pixels, 0) if len(pixels) else np.empty((0, 2))
    return Simulation(filename, header, pixels, np.array(groups).reshape(-1, 2), sky)


def simulate_sources(pa, n=12, spacing=60, peak=60, a=10, b=6, noise="white"):
    """
    Make an image of n x n copies of an extended source, in noise with an rms of
    1. The peak is in units of the rms, a/b are the FWHM in pixels, and pa is in
    degrees. Return the filename and the true (ra, dec) of the sources
    """
    sim = simulate(((0.0, 0.0, peak, a, b, pa),), noise=noise, n=n, spacing=spacing)
    return sim.filename, sim.sky


def find(filename, docov=True, innerclip=5, outerclip=4, rms=1.0, bkg=0.0, **kwargs):
    """Find the sources in a simulated image, which has an rms of 1"""
    return sf.SourceFinder().find_sources_in_image(
        filename,
        rms=rms,
        bkg=bkg,
        cores=1,
        progress=False,
        docov=docov,
        innerclip=innerclip,
        outerclip=outerclip,
        **kwargs,
    )


def pixel_positions(sim, sources):
    """The zero based (x, y) of some sources in a simulated image"""
    if len(sources) == 0:
        return np.empty((0, 2))
    return WCS(sim.header).all_world2pix([[s.ra, s.dec] for s in sources], 0)


def nearest(sim, sources):
    """
    For each source, the index of the nearest true component and how far away it
    is in pixels
    """
    xy = pixel_positions(sim, sources)
    if len(xy) == 0 or len(sim.pixels) == 0:
        return np.zeros(len(xy), dtype=int), np.full(len(xy), np.inf)
    offsets = np.hypot(
        xy[:, None, 0] - sim.pixels[None, :, 0], xy[:, None, 1] - sim.pixels[None, :, 1]
    )
    return offsets.argmin(axis=1), offsets.min(axis=1)


def isolated(sources):
    """The sources that are the only component of their island"""
    islands = [s.island for s in sources]
    return [s for s in sources if islands.count(s.island) == 1]


def pulls(sim, sources, truth, columns=COLUMNS):
    """
    How far each measurement is from the truth, in units of its uncertainty.

    Parameters
    ----------
    sim : Simulation
        Where the positions are taken from: each source is compared with the
        nearest true component.
    sources : list
        The measured sources.
    truth : dict
        The true value of every other column.
    columns : list
        The columns to compare.

    Returns
    -------
    pulls : dict
        An array for each column, of the sources that have an uncertainty.
    """
    index, _ = nearest(sim, sources)
    result = {}
    for name in columns:
        values = []
        for s, i in zip(sources, index):
            err = getattr(s, "err_" + name)
            if not err > 0:
                continue
            if name == "ra":
                # err_ra is an angle on the sky
                offset = (s.ra - sim.sky[i, 0]) * np.cos(np.radians(s.dec))
            elif name == "dec":
                offset = s.dec - sim.sky[i, 1]
            else:
                offset = getattr(s, name) - truth[name]
            values.append(offset / err)
        result[name] = np.array(values)
    return result


def summarise(all_pulls):
    """
    The numbers that say whether the measurements of a column are right.

    measured is how many sources have an uncertainty. bias is their mean offset
    from the truth in units of the uncertainty, which is 0 when the measurements
    are not biased. ratio is the scatter of the measurements about their mean
    over the quoted uncertainty, which is 1 when the uncertainties are correct:
    it does not include the bias, so that each is tested on its own.
    """
    metrics = {}
    for name, p in all_pulls.items():
        metrics["measured_" + name] = len(p)
        metrics["bias_" + name] = float(np.mean(p)) if len(p) > 1 else np.nan
        metrics["ratio_" + name] = float(np.std(p, ddof=1)) if len(p) > 1 else np.nan
    return metrics


def truth_catalogue(sim, peak, a, b, pa):
    """
    The true components of a simulated image as an input catalogue for priorized
    fitting. a/b are the FWHM in pixels.
    """
    catalogue = []
    for i, (ra, dec) in enumerate(sim.sky):
        source = ComponentSource()
        source.island, source.source = i, 0
        source.ra, source.dec = ra, dec
        source.peak_flux = peak
        source.a, source.b, source.pa = a * PIXEL, b * PIXEL, pa
        source.psf_a = source.psf_b = BEAM * PIXEL
        source.psf_pa = 0.0
        catalogue.append(source)
    return catalogue


# Every case has its own noise, so that they are independent of each other. The
# seed argument of the cases is for trying them with other noise: the thresholds
# of the truth tests were set from eight seeds, not from the one that is used.
BLIND_SEEDS = {"model": 1, "beam": 2, "white": 3}


@functools.cache
def blind_metrics(noise, docov, seed=None):
    """
    Blind source finding of 144 extended sources, in noise that is correlated as
    given, with (docov) or without the covariance of the pixels in the fit.
    """
    sim = simulate(noise=noise, seed=BLIND_SEEDS[noise] if seed is None else seed)
    found = isolated(find(sim.filename, docov=docov, innerclip=10, outerclip=5))
    os.remove(sim.filename)
    metrics = {"sources": len(found)}
    metrics.update(summarise(pulls(sim, found, EXTENDED_TRUTH)))
    return metrics


@functools.cache
def point_metrics(snr, seed=None):
    """
    Blind source finding of 144 point sources with the given peak, in the noise
    that the default mode assumes.
    """
    seed = 100 + int(snr) if seed is None else seed
    sim = simulate(((0.0, 0.0, float(snr), BEAM, BEAM, 0.0),), noise="model", seed=seed)
    sources = find(sim.filename)
    os.remove(sim.filename)
    index, offset = nearest(sim, sources)
    # a detection is within half a beam of where the source is
    matched = offset < BEAM / 2
    found = [s for s, m in zip(sources, matched) if m]
    truth = dict(peak_flux=float(snr))
    metrics = {
        "found": len(set(index[matched])),
        "other_detections": int(np.sum(~matched)),
    }
    metrics.update(summarise(pulls(sim, found, truth, ["ra", "dec", "peak_flux"])))
    return metrics


@functools.cache
def noise_metrics(seeds=NOISE_SEEDS):
    """Blind source finding in images of the noise that the default mode assumes"""
    detections = 0
    for seed in seeds:
        sim = simulate((), noise="model", n=0, size=NOISE_SIZE, seed=seed)
        detections += len(find(sim.filename, nonegative=False))
        os.remove(sim.filename)
    return {"false_detections": detections}


@functools.cache
def pair_metrics(snr, separation, seed=None, initialisers=None):
    """
    Blind source finding of 100 pairs of equal point sources, separated by the
    given number of beams, in the noise that the default mode assumes. Counts the
    pairs by the number of components that they were found as. The components of
    an island are guessed by the initialisers, the default one if not given.
    """
    half = separation * BEAM / 2
    point = (float(snr), BEAM, BEAM, 0.0)
    if seed is None:
        seed = 1000 + 10 * int(snr) + int(round(10 * separation))
    sim = simulate(
        ((0.0, -half, *point), (0.0, half, *point)), noise="model", n=10, seed=seed
    )
    xy = pixel_positions(sim, find(sim.filename, initialisers=initialisers))
    os.remove(sim.filename)
    counts = np.array(
        [
            np.sum(np.hypot(xy[:, 0] - xg, xy[:, 1] - yg) < half + 1.3 * BEAM)
            for xg, yg in sim.groups
        ]
    )
    return {
        "one_component": int(np.sum(counts == 1)),
        "two_components": int(np.sum(counts == 2)),
        "other": int(np.sum((counts != 1) & (counts != 2))),
    }


@functools.cache
def long_source_metrics(snr, major, seed=None, initialisers=None):
    """
    Blind source finding of 100 single sources that are longer than the beam:
    gaussians of the given number of beams along the major axis and one beam
    along the minor axis, in the noise that the default mode assumes. Counts the
    sources by the number of components that they were found as, where one is
    right. A source that was not found is among the others.
    """
    if seed is None:
        seed = 2000 + 10 * int(snr) + int(round(10 * major))
    source = (0.0, 0.0, float(snr), major * BEAM, BEAM, 30.0)
    sim = simulate((source,), noise="model", n=10, seed=seed)
    xy = pixel_positions(sim, find(sim.filename, initialisers=initialisers))
    os.remove(sim.filename)
    counts = np.array(
        [
            np.sum(np.hypot(xy[:, 0] - xg, xy[:, 1] - yg) < (major / 2 + 1.3) * BEAM)
            for xg, yg in sim.groups
        ]
    )
    return {
        "one_component": int(np.sum(counts == 1)),
        "two_components": int(np.sum(counts == 2)),
        "other": int(np.sum((counts != 1) & (counts != 2))),
    }


@functools.cache
def priorized_metrics(stage, seed=None):
    """
    Priorized fitting of 144 extended sources from a catalogue of their true
    parameters, in the noise that the default mode assumes. Stage 1 fits the
    flux, 2 the position as well, and 3 the shape as well.
    """
    sim = simulate(noise="model", seed=300 + stage if seed is None else seed)
    fitted = sf.SourceFinder().priorized_fit_islands(
        sim.filename,
        catalogue=truth_catalogue(sim, **EXTENDED),
        stage=stage,
        rms=1.0,
        bkg=0.0,
        cores=1,
        doregroup=False,
        progress=False,
    )
    os.remove(sim.filename)
    columns = ["peak_flux", "int_flux"]
    if stage >= 2:
        columns += ["ra", "dec"]
    if stage >= 3:
        columns += ["a", "b", "pa"]
    metrics = {"sources": len(fitted)}
    metrics.update(summarise(pulls(sim, fitted, EXTENDED_TRUTH, columns)))
    return metrics


@functools.cache
def priorized_point_metrics(stage, seed=None):
    """
    Priorized fitting of 144 point sources from a catalogue of their true
    parameters, in the noise that the default mode assumes. A point source has
    the size of the beam, as most sources of a catalogue do. The box in which
    such a source is fitted has an odd number of pixels along each axis, and
    that of the extended sources of priorized_metrics an even number.
    """
    peak = EXTENDED["peak"]
    sim = simulate(
        ((0.0, 0.0, peak, BEAM, BEAM, 0.0),),
        noise="model",
        seed=400 + stage if seed is None else seed,
    )
    fitted = sf.SourceFinder().priorized_fit_islands(
        sim.filename,
        catalogue=truth_catalogue(sim, peak, BEAM, BEAM, 0.0),
        stage=stage,
        rms=1.0,
        bkg=0.0,
        cores=1,
        doregroup=False,
        progress=False,
    )
    os.remove(sim.filename)
    columns = ["peak_flux", "int_flux"]
    if stage >= 2:
        columns += ["ra", "dec"]
    metrics = {"sources": len(fitted)}
    # the flux of a point source is its peak
    truth = dict(peak_flux=peak, int_flux=peak)
    metrics.update(summarise(pulls(sim, fitted, truth, columns)))
    return metrics


def all_metrics():
    """
    Every metric, as a dict from its name to its value. The cases that are
    recorded as expected failures only because their fits are unstable are left
    out: their numbers depend on the last digits of the arithmetic.
    """
    cases = {
        "blind/model noise/default": blind_metrics("model", True),
        "blind/beam noise/default": blind_metrics("beam", True),
        "blind/white noise/nocov": blind_metrics("white", False),
        "noise only": noise_metrics(),
    }
    for snr in POINT_SNRS:
        cases[f"points/snr {snr}"] = point_metrics(snr)
    for snr in PAIR_SNRS:
        for separation in PAIR_SEPARATIONS:
            cases[f"pairs/snr {snr}/{separation} beams"] = pair_metrics(snr, separation)
    for snr, separation in FAINT_PAIRS:
        cases[f"pairs/snr {snr}/{separation} beams"] = pair_metrics(snr, separation)
    for snr, major in LONG_SOURCES:
        name = f"long sources/snr {snr}/{major} by 1 beams"
        cases[name] = long_source_metrics(snr, major)
        cases["initialisers/" + name] = long_source_metrics(
            snr, major, initialisers=EVERY_INITIALISER
        )
    for snr, separation in INITIALISER_PAIRS:
        cases[f"initialisers/pairs/snr {snr}/{separation} beams"] = pair_metrics(
            snr, separation, initialisers=EVERY_INITIALISER
        )
    for stage in (1, 2, 3):
        cases[f"priorized/stage {stage}"] = priorized_metrics(stage)
        cases[f"priorized points/stage {stage}"] = priorized_point_metrics(stage)
    return {
        f"{case}/{name}": value
        for case, metrics in cases.items()
        for name, value in metrics.items()
    }
