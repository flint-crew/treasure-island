"""
The fit of one island, as functions of an :class:`Island`.

An island is cut out of the image, its components are guessed, fitted and
converted to sources. Each step is a function that takes what it needs as
arguments, so that the steps can be followed, tested and replaced one at a
time.

This module is private while the model is still described by an
lmfit.Parameters object: the signatures of these functions will change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lmfit
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter, minimum_filter

from .fitting import Bmatrix, Cmatrix, covar_errors, do_lmfit
from .logging import logger
from .models import DummyLM, IslandFittingData
from .wcs_helpers import Beam, WCSHelper

# between the FWHM of a gaussian and its sigma, which the fit works with
CC2FHWM = 2 * math.sqrt(2 * math.log(2))
FWHM2CC = 1 / CC2FHWM

# The noise is taken to be correlated between pixels as a gaussian that is
# this much narrower than the beam
NOISE_CORRELATION = 1 / np.sqrt(2)


@dataclass(frozen=True, eq=False)
class Island:
    """
    One island of an image, with what is needed to fit it.

    The arrays are the box of the island: rows xmin to xmax and columns ymin
    to ymax of the image, where xmax and ymax are not included.
    """

    number: int
    # the pixels of the island, and blank for the other pixels of the box
    data: NDArray[np.floating]
    rms: NDArray[np.floating]
    bkg: NDArray[np.floating]
    # -1 at a local maximum of the image, 1 at a local minimum, and 0 elsewhere
    curvature: NDArray[np.int8]
    xmin: int
    xmax: int
    ymin: int
    ymax: int
    # the beam in pixels, at the centre of the box
    pixbeam: Beam
    # the seed and the flood clip, in units of the noise
    innerclip: float
    outerclip: float
    # no more than this many components are fitted, if it is not None
    max_summits: int | None
    # measure the island as a whole too
    doislandflux: bool


@dataclass(frozen=True, eq=False)
class PixelFit:
    """The fit of a model to the pixels of an island"""

    # what lmfit returns, or a DummyLM when nothing was fitted
    result: lmfit.minimizer.MinimizerResult | DummyLM
    # the parameters of the fit, with their uncertainties
    model: lmfit.Parameters


def curvature(
    image: NDArray[np.floating], xmin: int, xmax: int, ymin: int, ymax: int
) -> NDArray[np.int8]:
    """
    Where a box of an image has its local maxima (-1) and minima (1).

    A pixel on the edge of the box is compared with its neighbours outside
    of the box too, where the image has them.
    """
    # a buffer of 1 pixel around the box, where the image has one
    buffx = [xmin - max(xmin - 1, 0), min(xmax + 1, image.shape[0]) - xmax]
    buffy = [ymin - max(ymin - 1, 0), min(ymax + 1, image.shape[1]) - ymax]
    box = image[xmin - buffx[0] : xmax + buffx[1], ymin - buffy[0] : ymax + buffy[0]]
    icurve = np.zeros(
        shape=(
            xmax - xmin + buffx[0] + buffx[1],
            ymax - ymin + buffy[0] + buffy[1],
        ),
        dtype=np.int8,
    )
    icurve[np.where(maximum_filter(box, size=3) == box)] = -1
    icurve[np.where(minimum_filter(box, size=3) == box)] = 1
    # without the buffer
    return icurve[
        buffx[0] : icurve.shape[0] - buffx[1], buffy[0] : icurve.shape[1] - buffy[1]
    ]


def make_island(
    island_data: IslandFittingData,
    image: NDArray[np.floating],
    bkg: NDArray[np.floating],
    rms: NDArray[np.floating],
    wcshelper: WCSHelper,
) -> Island | None:
    """
    Cut an island out of the image and its maps, with what is needed to fit
    it. None if there is no beam at the island, which is then not fitted.

    Parameters
    ----------
    island_data : :class:`AegeanTools.models.IslandFittingData`
        The pixels of the island and where they are in the image.

    image, bkg, rms : 2d-array
        The image, with its background subtracted, and the maps of the
        background and of the noise.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
        For the beam at the island.
    """
    innerclip, outerclip, max_summits = island_data.scalars
    xmin, xmax, ymin, ymax = island_data.offsets

    logger.debug(f"xmin xmax ymin ymax {xmin} {xmax} {ymin} {ymax}")

    # the beam at the centre of the island
    midra, middec = wcshelper.pix2sky([0.5 * (xmax + xmin), 0.5 * (ymax + ymin)])
    logger.debug(f"midra middex {midra} {middec}")
    try:
        wcshelper.get_psf_sky2pix(midra, middec)
    except ValueError:
        # This island has no psf or is not 'on' the sky, ignore it
        logger.debug("Beam sky2pix failed. Island has invalid WCS/Beam - Skipping.")
        return None

    icurve = curvature(image, xmin, xmax, ymin, ymax)

    a, b, pa = wcshelper.get_psf_pix2pix((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)
    if not np.all(np.isfinite((a, b, pa))):
        # This island has no psf or is not 'on' the sky, ignore it
        logger.debug("Island has invalid WCS/Beam - Skipping.")
        return None

    return Island(
        number=island_data.isle_num,
        data=island_data.i,
        rms=rms[xmin:xmax, ymin:ymax],
        bkg=bkg[xmin:xmax, ymin:ymax],
        curvature=icurve,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        pixbeam=Beam(a, b, pa),
        innerclip=innerclip,
        outerclip=outerclip,
        max_summits=max_summits,
        doislandflux=island_data.doislandflux,
    )


def fit_pixels(
    data: NDArray[np.floating],
    params: lmfit.Parameters,
    pixbeam: Beam,
    noise: float,
    docov: bool,
) -> PixelFit:
    """
    Fit a model to the pixels of an island, and estimate the uncertainties of
    its parameters.

    Parameters
    ----------
    data : 2d-array
        The pixels of the island, and blank for those that are not fitted.

    params : :class:`lmfit.Parameters`
        The model, with the values to start from and their limits.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
        The beam in pixels, which gives the correlation of the noise.

    noise : float
        The noise of the island, for the uncertainties.

    docov : bool
        Take the correlation of the noise between pixels into account.
    """
    if docov:
        mx, my = np.where(np.isfinite(data))
        C = Cmatrix(
            mx,
            my,
            pixbeam.a * FWHM2CC * NOISE_CORRELATION,
            pixbeam.b * FWHM2CC * NOISE_CORRELATION,
            pixbeam.pa,
        )
        B = Bmatrix(C)
    else:
        C = B = None
    result, _ = do_lmfit(data, params, B=B)
    # the uncertainties, for which the fit has to know the noise
    model = covar_errors(result.params, data, errs=noise, B=B, C=C)
    return PixelFit(result=result, model=model)
