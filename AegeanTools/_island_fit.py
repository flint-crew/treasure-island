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

import copy
import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import lmfit
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter

from . import flags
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


def flood(
    data: NDArray[np.floating],
    rmsimg: NDArray[np.floating],
    innerclip: float,
    outerclip: float | None = None,
) -> Iterator[tuple[NDArray[np.floating], int, int, int, int]]:
    """
    Segment an image into islands and yield one island at a time.

    Works for an entire image, and also for the components within an island.

    Parameters
    ----------
    data : 2d-array
      Image array.

    rmsimg : 2d-array
      Noise image.

    innerclip, outerclip : float
      Seed (inner) and flood (outer) clipping values.

    Yields
    ------
    data_box : 2d-array
      A island of sources with subthreshold values masked.

    xmin, xmax, ymin, ymax : int
      The corners of the data_box within the initial data array.
    """

    if outerclip is None:
        outerclip = innerclip

    # compute SNR image (data has already been background subtracted)
    snr = abs(data) / rmsimg
    # mask of pixles that are above the outerclip
    a = snr >= outerclip
    # segmentation a la scipy
    l, n = label(a)
    f = find_objects(l)

    if n == 0:
        logger.debug("There are no pixels above the clipping limit")
        return
    logger.debug(f"{data.shape} Found {n} islands total above flood limit")
    # Yield values as before, though they are not sorted by flux
    for i in range(n):
        xmin, xmax = f[i][0].start, f[i][0].stop
        ymin, ymax = f[i][1].start, f[i][1].stop
        if np.any(snr[xmin:xmax, ymin:ymax] > innerclip):  # obey inner clip constraint
            # logger.info("{1} Island {0} is above the inner clip limit"
            #               .format(i, data.shape))

            # Flag pixel that are either below the flood level
            # or belong to other islands that happen to be within
            # the bounding box
            island_mask = (snr[xmin:xmax, ymin:ymax] < outerclip) | (
                l[xmin:xmax, ymin:ymax] != i + 1
            )
            data_box = copy.deepcopy(
                data[xmin:xmax, ymin:ymax]
            )  # copy so that we don't blank the master data

            # blank out the bad pixels
            data_box[island_mask] = np.nan
            # check if there are any pixels left unmasked
            if not np.any(np.isfinite(data_box)):
                # logger.info("{1} Island {0} has no non-masked pixels"
                #               .format(i,data.shape))
                continue

            # logger.info("{1} Island {0} will be fit"
            #               .format(i, data.shape))
            yield data_box, xmin, xmax, ymin, ymax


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


def initial_parameters(
    data: NDArray[np.floating],
    rmsimg: NDArray[np.floating],
    curve: NDArray[np.int8],
    innerclip: float,
    outerclip: float | None,
    offsets: Sequence[int],
    max_summits: int | None,
    wcshelper: WCSHelper,
) -> lmfit.Parameters | None:
    """
    Estimates the number of sources in an island and returns
    initial parameters for the fit as well as limits on those parameters.

    Parameters
    ----------
    data : 2d-array
      (sub) image of flux values. Background should be subtracted.

    rmsimg : 2d-array
      Image of 1sigma values

    curve : 2d-array
      Image of curvature values [-1,0,+1]

    innerclip, outerclip : float
      Inner and outer level for clipping (sigmas).

    offsets : (int, int)
      The (x,y) offset of data within it's parent image

    max_summits : int
      If not None, only this many summits/components will be fit. More
      components may be present in the island, but subsequent components
      will not have free parameters.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the beam at each component.

    Returns
    -------
    model : :class:`lmfit.Parameters`
      The initial estimate of parameters for the components
      within this island.
    """

    debug_on = logger.isEnabledFor(logging.DEBUG)
    is_flag = 0

    # check to see if this island is a negative peak since we need to
    # treat such cases slightly differently
    isnegative = np.nanmax(data[np.isfinite(data)]) < 0
    if isnegative:
        logger.debug("[is a negative island]")

    if outerclip is None:
        outerclip = innerclip

    logger.debug(f" - shape {data.shape}")

    if not data.shape == curve.shape:
        logger.error("data and curvature are mismatched")
        logger.error(f"data:{data.shape} curve:{curve.shape}")
        raise AssertionError()

    # For small islands we can't do a 6 param fit
    # Don't count the NaN values as part of the island
    non_nan_pix = len(data[np.where(np.isfinite(data))].ravel())
    if non_nan_pix < 4:
        logger.debug("FITERRSMALL!")
        is_flag |= flags.FITERRSMALL
    elif non_nan_pix <= 6:
        logger.debug("FIXED2PSF")
        is_flag |= flags.FIXED2PSF

    if debug_on:
        logger.debug(f" - size {len(data.ravel())}")

    if (
        min(data.shape) <= 2
        or (is_flag & flags.FITERRSMALL)
        or (is_flag & flags.FIXED2PSF)
    ):
        # 1d islands or small islands only get one source
        if debug_on:
            logger.debug("Tiny summit detected")
            logger.debug(f"{data}")
        summits = [(data, 0, data.shape[0], 0, data.shape[1])]
        # and are constrained to be point sources
        is_flag |= flags.FIXED2PSF
    else:
        if isnegative:
            # the summit should be able to include all pixels within
            # the island not just those above innerclip
            kappa_sigma = np.where(
                curve > 0.5,
                np.where(data + outerclip * rmsimg < 0, data, np.nan),
                np.nan,
            )
        else:
            kappa_sigma = np.where(
                -1 * curve > 0.5,
                np.where(data - outerclip * rmsimg > 0, data, np.nan),
                np.nan,
            )
        summits = list(flood(kappa_sigma, np.ones(kappa_sigma.shape), 0))

    params = lmfit.Parameters()
    i = 0
    summits_considered = 0
    # This can happen when the image contains regions of nans
    # the data/noise indicate an island,
    # but the curvature doesn't back it up.
    if len(summits) < 1:
        logger.debug(f"Island has {len(summits)} summits")
        return None

    # add summits in reverse order of peak SNR - ie brightest first
    for summit, xmin, xmax, ymin, ymax in sorted(
        summits, key=lambda x: np.nanmax(-1.0 * abs(x[0]))
    ):
        summits_considered += 1
        summit_flag = is_flag
        if debug_on:
            logger.debug(
                f"Summit({i}) - shape:{summit.shape} x:[{ymin}-{ymax}] y:[{xmin}-{xmax}]"
            )
        try:
            if isnegative:
                amp = np.nanmin(summit)
                xpeak, ypeak = np.unravel_index(np.nanargmin(summit), summit.shape)
            else:
                amp = np.nanmax(summit)
                xpeak, ypeak = np.unravel_index(np.nanargmax(summit), summit.shape)
        except ValueError as e:
            if "All-NaN" in str(e):
                logger.warning("Summit of nan's detected - this shouldn't happen")
                continue
            else:
                raise e

        if debug_on:
            logger.debug(f" - max is {amp:f}")
            logger.debug(f" - peak at {xpeak},{ypeak}")
        yo = ypeak + ymin
        xo = xpeak + xmin

        # Summits are allowed to include pixels that are between the
        # outer and inner clip. This means that sometimes we get
        # a summit that has all it's pixels below the inner clip.
        # So we test for that here.
        snr = np.nanmax(
            abs(
                data[xmin : xmax + 1, ymin : ymax + 1]
                / rmsimg[xmin : xmax + 1, ymin : ymax + 1]
            )
        )
        if snr < innerclip:
            logger.debug(f"Summit has SNR {snr} < innerclip {innerclip}: skipping")
            continue

        # allow amp to be 5% or (innerclip) sigma higher
        # TODO: the 5% should depend on the beam sampling
        # note: when innerclip is 400 this becomes rather stupid
        if amp > 0:
            amp_min, amp_max = (
                0.95 * min(outerclip * rmsimg[xo, yo], amp),
                amp * 1.05 + innerclip * rmsimg[xo, yo],
            )
        else:
            amp_max, amp_min = (
                0.95 * max(-outerclip * rmsimg[xo, yo], amp),
                amp * 1.05 - innerclip * rmsimg[xo, yo],
            )

        if debug_on:
            logger.debug(f"a_min {amp_min}, a_max {amp_max}")

        a, b, pa = wcshelper.get_psf_pix2pix(yo + offsets[0], xo + offsets[1])
        if not (np.all(np.isfinite((a, b, pa)))):
            logger.debug(" Summit has invalid WCS/Beam - Skipping.")
            continue
        pixbeam = Beam(a, b, pa)

        # set a square limit based on the size of the pixbeam
        xo_lim = 0.5 * np.hypot(pixbeam.a, pixbeam.b)
        yo_lim = xo_lim

        yo_min, yo_max = yo - yo_lim, yo + yo_lim

        xo_min, xo_max = xo - xo_lim, xo + xo_lim

        # the size of the island
        xsize = data.shape[0]
        ysize = data.shape[1]

        # initial shape is the psf
        sx = pixbeam.a * FWHM2CC
        sy = pixbeam.b * FWHM2CC

        # lmfit does silly things if we start with these
        # two parameters being equal
        sx = max(sx, sy * 1.01)

        # constraints are based on the shape of the island
        # sx,sy can become flipped so we set the min/max account for this
        sx_min, sx_max = (
            sy * 0.8,
            max((max(xsize, ysize) + 1) * math.sqrt(2) * FWHM2CC, sx * 1.1),
        )
        sy_min, sy_max = (
            sy * 0.8,
            max((max(xsize, ysize) + 1) * math.sqrt(2) * FWHM2CC, sx * 1.1),
        )

        theta = pixbeam.pa  # Degrees
        flag = summit_flag

        # check to see if we are going to fit this component
        if max_summits is not None:
            maxxed = i >= max_summits
        else:
            maxxed = False

        # components that are not fit need appropriate flags
        if maxxed:
            summit_flag |= flags.NOTFIT
            summit_flag |= flags.FIXED2PSF

        if debug_on:
            logger.debug(" - var val min max | min max")
            logger.debug(f" - amp {amp} {amp_min} {amp_max} ")
            logger.debug(f" - xo {xo} {xo_min} {xo_max} ")
            logger.debug(f" - yo {yo} {yo_min} {yo_max} ")
            logger.debug(
                f" - sx {sx} {sx_min} {sx_max} | {sx_min * CC2FHWM} {sx_max * CC2FHWM}"
            )
            logger.debug(
                f" - sy {sy} {sy_min} {sy_max} | {sy_min * CC2FHWM} {sy_max * CC2FHWM}"
            )
            logger.debug(f" - theta {theta} {-180} {180}")
            logger.debug(f" - flags {flag}")
            logger.debug(f" - fit?  {not maxxed}")

        # TODO: figure out how incorporate the circular constraint on sx/sy
        prefix = f"c{i}_"
        params.add(prefix + "amp", value=amp, min=amp_min, max=amp_max, vary=not maxxed)
        params.add(
            prefix + "xo",
            value=xo,
            min=float(xo_min),
            max=float(xo_max),
            vary=not maxxed,
        )
        params.add(
            prefix + "yo",
            value=yo,
            min=float(yo_min),
            max=float(yo_max),
            vary=not maxxed,
        )

        if summit_flag & flags.FIXED2PSF > 0:
            psf_vary = False
        else:
            psf_vary = not maxxed
        params.add(prefix + "sx", value=sx, min=sx_min, max=sx_max, vary=psf_vary)
        params.add(prefix + "sy", value=sy, min=sy_min, max=sy_max, vary=psf_vary)
        params.add(prefix + "theta", value=theta, vary=psf_vary)
        params.add(prefix + "flags", value=summit_flag, vary=False)

        # starting at zero allows the maj/min axes to be fit better.
        # if params[prefix + 'theta'].vary:
        #     params[prefix + 'theta'].value = 0

        i += 1
    if debug_on:
        logger.debug(f"Estimated sources: {i}")
    # remember how many components are fit.
    params.add("components", value=i, vary=False)
    # params.components=i
    if params["components"].value < 1:
        logger.debug(f"Considered {summits_considered} summits, accepted {i}")
    return params
