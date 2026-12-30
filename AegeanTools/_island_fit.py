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
import multiprocessing
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import lmfit
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter
from scipy.special import erf

from . import flags
from .angle_tools import bear, dec2dms, dec2hms, gcd
from .exceptions import AegeanNaNModelError
from .fitting import (
    Bmatrix,
    Cmatrix,
    bias_correct,
    covar_errors,
    do_lmfit,
    elliptical_gaussian,
    errors,
)
from .logging import logger
from .models import ComponentSource, DummyLM, IslandFittingData, IslandSource
from .msq2 import MarchingSquares
from .wcs_helpers import Beam, WCSHelper

# between the FWHM of a gaussian and its sigma, which the fit works with
CC2FHWM = 2 * math.sqrt(2 * math.log(2))
FWHM2CC = 1 / CC2FHWM

# The noise is taken to be correlated between pixels as a gaussian that is
# this much narrower than the beam
NOISE_CORRELATION = 1 / np.sqrt(2)

# and this part of its variance is taken not to be correlated between pixels at
# all. Without it there are patterns of pixels, such as those that change from
# one pixel to the next, in which the noise would have no power. The fit gives
# such a pattern all the weight it can, so that anything in it that is not the
# source, however small, decides the fit. See noise_correlation
NOISE_FLOOR = 1e-3


@dataclass(frozen=True, eq=False)
class Island:
    """
    One island of an image: what the image and its maps hold of it. How it is
    to be fitted is not here, but in :class:`FitOptions`.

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


@dataclass(frozen=True)
class FitOptions:
    """
    How the islands of an image are fitted. It is the same for every island of
    a run, where an :class:`Island` is what the image holds of one of them.
    """

    # the seed and the flood clip, in units of the noise
    innerclip: float
    outerclip: float
    # no more than this many components of an island are fitted, if not None
    max_summits: int | None = None
    # take the correlation of the noise between pixels into account
    docov: bool = True
    # correct the fit for the bias that this correlation gives
    dobias: bool = False
    # measure each island as a whole too
    doislandflux: bool = False


@dataclass(frozen=True, eq=False)
class PixelFit:
    """The fit of a model to the pixels of an island"""

    # what lmfit returns
    result: lmfit.minimizer.MinimizerResult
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
    box = image[xmin - buffx[0] : xmax + buffx[1], ymin - buffy[0] : ymax + buffy[1]]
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
    )


def noise_correlation(data: NDArray[np.floating], pixbeam: Beam) -> NDArray[np.float64]:
    """
    How the noise is taken to be correlated between the pixels of an island:
    as a gaussian with the shape of the beam, made narrower by
    NOISE_CORRELATION, for all of the variance but NOISE_FLOOR, which is not
    correlated.

    Parameters
    ----------
    data : 2d-array
        The pixels of the island, and blank for those that are not fitted.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
        The beam in pixels.

    Returns
    -------
    C : 2d-array
        The correlation of every pixel that is not blank with every other, in
        the order that numpy.where gives them. A pixel has a correlation of 1
        with itself.

    Notes
    -----
    The floor is a small number, and what it does is large. Without it the
    smallest eigenvalues of this matrix are near zero: for a beam of 8 pixels
    or more they are zero to the precision of the numbers. The fit weights each
    pattern of pixels by the inverse of its eigenvalue, so those patterns had
    weights that were limited only by an arbitrary clamp. The floor is a lower
    limit to the eigenvalues, and so an upper limit to the weights.

    With the floor at 1e-4 to 1e-2 the results are the same for noise that is
    correlated. Noise that is not correlated needs 1e-3 or more: without a
    floor the fit of such an image is wrong altogether.
    """
    mx, my = np.where(np.isfinite(data))
    C = Cmatrix(
        mx,
        my,
        pixbeam.a * FWHM2CC * NOISE_CORRELATION,
        pixbeam.b * FWHM2CC * NOISE_CORRELATION,
        pixbeam.pa,
    )
    # a pixel still has the variance of the noise, of which the floor is a part
    C *= 1 - NOISE_FLOOR
    C[np.diag_indices_from(C)] += NOISE_FLOOR
    return C


def fit_pixels(
    data: NDArray[np.floating],
    params: lmfit.Parameters,
    *,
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
    # B is what the fit weights the pixels with, see fitting.Bmatrix
    B = Bmatrix(noise_correlation(data, pixbeam)) if docov else None
    result, _ = do_lmfit(data, params, B=B)
    # the uncertainties, for which the fit has to know the noise. They are made
    # with B, as the fit was
    model = covar_errors(result.params, data, errs=noise, B=B)
    return PixelFit(result=result, model=model)


def initial_parameters(
    *,
    data: NDArray[np.floating],
    rmsimg: NDArray[np.floating],
    curve: NDArray[np.int8],
    innerclip: float,
    outerclip: float | None,
    origin: tuple[int, int],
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

    origin : (int, int)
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

        a, b, pa = wcshelper.get_psf_pix2pix(yo + origin[0], xo + origin[1])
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


def fix_shape(source: ComponentSource) -> None:
    """
    Ensure that a>=b for a source, which is changed in place.
    If a<b then swap a/b and increment pa by 90.
    err_a/err_b are also swapped as needed.
    """
    if source.a < source.b:
        source.a, source.b = source.b, source.a
        source.err_a, source.err_b = source.err_b, source.err_a
        source.pa += 90


def pa_limit(pa: float) -> float:
    """
    Position angle is periodic with period 180 deg.
    Constrain pa such that -90<pa<=90
    """
    while pa <= -90:
        pa += 180
    while pa > 90:
        pa -= 180
    return pa


def to_components(
    *,
    result: lmfit.minimizer.MinimizerResult | DummyLM,
    model: lmfit.Parameters,
    isle_num: int,
    xmin: float,
    ymin: float,
    is_flag: int,
    bkg: NDArray[np.floating],
    rms: NDArray[np.floating],
    wcshelper: WCSHelper,
) -> list[ComponentSource]:
    """
    Convert the fit of an island into its components, in sky coordinates.

    Parameters
    ----------
    result : lmfit.MinimizerResult
      The fitting results.

    model : lmfit.Parameters
      The model that was fit. It is not changed.

    isle_num : int
      The number of the island.

    xmin, ymin : int
      Where the box of the island starts in the image.

    is_flag : int
      Flags that should be added to the components,
      in addition to those within the model.

    bkg, rms : 2d-array
      The background and the noise in the box of the island.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the sky coordinates and the beam.

    Returns
    -------
    sources : list
      The components.
    """
    residual = np.median(result.residual), np.std(result.residual)

    sources = []
    for j in range(int(model["components"].value)):
        src_flags = is_flag
        source = ComponentSource()
        source.island = isle_num
        source.source = j
        logger.debug(f" component {j}")
        prefix = f"c{j}_"
        xo = model[prefix + "xo"].value
        yo = model[prefix + "yo"].value
        sx = model[prefix + "sx"].value
        sy = model[prefix + "sy"].value
        theta = model[prefix + "theta"].value
        amp = model[prefix + "amp"].value
        src_flags |= int(model[prefix + "flags"].value)

        # these are goodness of fit statistics for the entire island.
        source.residual_mean = residual[0]
        source.residual_std = residual[1]
        # set the flags
        source.flags = src_flags

        # #pixel pos within island +
        # island offset within region +
        # region offset within image +
        # 1 for luck
        # (pyfits->fits conversion = luck)
        x_pix = xo + xmin + 1
        y_pix = yo + ymin + 1
        # ------ extract source parameters ------

        # fluxes
        # the background and the noise are those of the pixel that is
        # nearest to the component. bkg and rms are the maps within the
        # box of the island, so xo and yo index them, and are clamped to
        # the edge of the box
        y = max(min(int(round(yo)), bkg.shape[1] - 1), 0)
        x = max(min(int(round(xo)), bkg.shape[0] - 1), 0)
        if not (np.isfinite(bkg[x, y]) and np.isfinite(rms[x, y])):
            # the component is on a blank pixel, at the edge of the image:
            # use the nearest pixel of the box that is not blank
            filled = np.argwhere(np.isfinite(bkg) & np.isfinite(rms))
            if len(filled) > 0:
                distance = (filled[:, 0] - xo) ** 2 + (filled[:, 1] - yo) ** 2
                x, y = filled[np.argmin(distance)]
        source.background = bkg[x, y]
        source.local_rms = rms[x, y]
        source.peak_flux = amp

        # all params are in degrees
        (
            source.ra,
            source.dec,
            source.a,
            source.b,
            source.pa,
        ) = wcshelper.pix2sky_ellipse((x_pix, y_pix), sx * CC2FHWM, sy * CC2FHWM, theta)
        source.a *= 3600  # arcseconds
        source.b *= 3600
        # if one of these values are nan then there has been some problem
        # with the WCS handling
        if not all(np.isfinite((source.ra, source.dec, source.a, source.b, source.pa))):
            src_flags |= flags.WCSERR
        # negative degrees is valid for RA, but I don't want them.
        if source.ra < 0:
            source.ra += 360
        source.ra_str = dec2hms(source.ra)
        source.dec_str = dec2dms(source.dec)

        # calculate integrated flux
        source.int_flux = source.peak_flux * sx * sy * CC2FHWM**2 * np.pi
        # scale Jy/beam -> Jy using the area of the beam
        source.int_flux /= wcshelper.get_beamarea_pix(source.ra, source.dec)

        # Calculate errors for params that were fit (as well as int_flux).
        # They need the position in the image, and the model has that in the
        # box of the island
        errors(source, model, wcshelper, pixel=(x_pix, y_pix))

        # force a>=b, after calculating their errors so that those are swapped too
        fix_shape(source)
        # limit the pa to be in (-90,90]
        source.pa = pa_limit(source.pa)

        # keep any flags that were added when calculating the errors
        source.flags |= src_flags
        # add psf info
        local_beam = wcshelper.get_skybeam(source.ra, source.dec)
        if local_beam is not None:
            source.psf_a = local_beam.a * 3600
            source.psf_b = local_beam.b * 3600
            source.psf_pa = local_beam.pa
        else:
            source.psf_a = 0
            source.psf_b = 0
            source.psf_pa = 0
        sources.append(source)
        logger.debug(source)
    return sources


def blank_island(
    *,
    image: NDArray[np.floating],
    idata: NDArray[np.floating],
    rms: NDArray[np.floating],
    outerclip: float,
    xmin: int,
    ymin: int,
) -> None:
    """
    Blank the pixels of an island in the image, which is changed in place.

    Parameters
    ----------
    image : 2d-array
      The image.

    idata, rms : 2d-array
      The pixels of the island and the noise, in the box of the island.

    outerclip : float
      The flood clip. Pixels of the island that are above it are blanked.

    xmin, ymin : int
      Where the box of the island starts in the image.
    """
    idx, idy = np.where(abs(idata) - outerclip * rms > 0)
    idx += xmin
    idy += ymin
    image[idx, idy] = np.nan


def to_island_source(
    *,
    idata: NDArray[np.floating],
    isle_num: int,
    components: int,
    box: tuple[int, int, int, int],
    outerclip: float,
    bkg: NDArray[np.floating],
    rms: NDArray[np.floating],
    wcshelper: WCSHelper,
) -> IslandSource:
    """
    Measure an island as a whole: its flux, its extent and its outline.

    Parameters
    ----------
    idata : 2d-array
      The pixels of the island.

    isle_num : int
      The number of the island.

    components : int
      The number of components that were found in the island.

    box : (xmin, xmax, ymin, ymax)
      The box of the island in the image.

    outerclip : float
      The flood clip. The pixels above it are those of the island.

    bkg, rms : 2d-array
      The background and the noise in the box of the island.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the sky coordinates and the beam.
    """
    xmin, xmax, ymin, ymax = box
    logger.debug(f"Integrated flux for island {isle_num}")
    kappa_sigma = np.where(abs(idata) - outerclip * rms > 0, idata, np.nan)
    logger.debug(f"- island shape is {kappa_sigma.shape}")

    source = IslandSource()
    source.flags = 0
    source.island = isle_num
    source.components = components
    source.peak_flux = np.nanmax(kappa_sigma)
    # check for negative islands
    if source.peak_flux < 0:
        source.peak_flux = np.nanmin(kappa_sigma)
    logger.debug(f"- peak flux {source.peak_flux}")

    # positions and background
    # if a component has been refit then it might have flux = np.nan
    positions: Sequence[Any]
    if np.isfinite(source.peak_flux):
        positions = np.where(kappa_sigma == source.peak_flux)
    else:
        positions = [[kappa_sigma.shape[0] / 2], [kappa_sigma.shape[1] / 2]]
    xy = positions[0][0] + xmin, positions[1][0] + ymin
    radec = wcshelper.pix2sky(xy)
    source.ra = radec[0]

    # convert negative ra's to positive ones
    if source.ra < 0:
        source.ra += 360

    source.dec = radec[1]
    source.ra_str = dec2hms(source.ra)
    source.dec_str = dec2dms(source.dec)
    source.background = bkg[positions[0][0], positions[1][0]]
    source.local_rms = rms[positions[0][0], positions[1][0]]
    source.x_width, source.y_width = idata.shape
    source.pixels = int(sum(np.isfinite(kappa_sigma).ravel() * 1.0))
    source.extent = [xmin, xmax, ymin, ymax]

    # TODO: investigate what happens when the sky coords are
    #       skewed w.r.t the pixel coords

    # calculate the area of the island as a fraction of the
    # area of the bounding box
    bl = wcshelper.pix2sky([xmax, ymin])
    tl = wcshelper.pix2sky([xmax, ymax])
    tr = wcshelper.pix2sky([xmin, ymax])
    height = gcd(tl[0], tl[1], bl[0], bl[1])
    width = gcd(tl[0], tl[1], tr[0], tr[1])
    area = height * width
    source.area = (
        area * source.pixels / source.x_width / source.y_width
    )  # area is in deg^2

    # create contours around the data which was used in fitting
    msq = MarchingSquares(kappa_sigma)
    source.contour = [(a[0] + xmin, a[1] + ymin) for a in msq.perimeter]
    # calculate the maximum angular size of this island,
    # using a brute force method
    source.max_angular_size = 0
    for i, pos1 in enumerate(source.contour):
        radec1 = wcshelper.pix2sky(pos1)
        for j, pos2 in enumerate(source.contour[i:]):
            radec2 = wcshelper.pix2sky(pos2)
            dist = gcd(radec1[0], radec1[1], radec2[0], radec2[1])
            if dist > source.max_angular_size:
                source.max_angular_size = dist
                source.pa = bear(radec1[0], radec1[1], radec2[0], radec2[1])
                source.max_angular_size_anchors = [
                    pos1[0],
                    pos1[1],
                    pos2[0],
                    pos2[1],
                ]

    logger.debug(
        f"- peak position {source.ra_str}, {source.dec_str} [{positions[0][0]},{positions[1][0]}]"
    )

    # integrated flux
    beam_area_pix = wcshelper.get_beamarea_pix(source.ra, source.dec)
    beam_area = wcshelper.get_beamarea_deg2(source.ra, source.dec)
    isize = source.pixels  # number of non zero pixels
    logger.debug(f"- pixels used {isize}")
    source.int_flux = np.nansum(kappa_sigma)  # total flux Jy/beam
    logger.debug(f"- sum of pixles {source.int_flux}")
    source.int_flux *= 4.0 * np.log(2.0) / beam_area_pix  # total flux in Jy
    logger.debug(f"- integrated flux {source.int_flux}")
    eta = (
        erf(np.sqrt(-1 * np.log(abs(source.local_rms * outerclip / source.peak_flux))))
        ** 2
    )
    logger.debug(f"- eta {eta}")
    source.eta = eta
    source.beam_area = beam_area

    # I don't know how to calculate this error so we'll set it to nan
    source.err_int_flux = np.nan
    return source


def guess_island(
    island: Island, options: FitOptions, wcshelper: WCSHelper
) -> lmfit.Parameters | None:
    """
    The initial guess of the components of an island, from its summits: see
    :func:`initial_parameters`. None if the island has no summit.
    """
    return initial_parameters(
        data=island.data,
        rmsimg=island.rms,
        curve=island.curvature,
        innerclip=options.innerclip,
        outerclip=options.outerclip,
        origin=(island.xmin, island.ymin),
        max_summits=options.max_summits,
        wcshelper=wcshelper,
    )


def island_sources(
    island: Island,
    result: lmfit.minimizer.MinimizerResult | DummyLM,
    model: lmfit.Parameters,
    is_flag: int,
    options: FitOptions,
    wcshelper: WCSHelper,
) -> list[ComponentSource | IslandSource]:
    """
    The sources of a fitted island: its components, from
    :func:`to_components`, and the island itself, from
    :func:`to_island_source`, if the options have doislandflux.

    Parameters
    ----------
    island : :class:`Island`
      The island that was fitted.

    result : lmfit.MinimizerResult
      The fitting results, or a DummyLM if nothing was fitted.

    model : lmfit.Parameters
      The model that was fit.

    is_flag : int
      Flags to add to the components.

    options : :class:`FitOptions`
      Whether the island is measured, and its flood clip.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the sky coordinates and the beam.
    """
    components = to_components(
        result=result,
        model=model,
        isle_num=island.number,
        xmin=island.xmin,
        ymin=island.ymin,
        is_flag=is_flag,
        bkg=island.bkg,
        rms=island.rms,
        wcshelper=wcshelper,
    )
    sources: list[ComponentSource | IslandSource] = [*components]
    if options.doislandflux:
        sources.append(
            to_island_source(
                idata=island.data,
                isle_num=island.number,
                # an island without components is said to have one
                components=max(len(components), 1),
                box=(island.xmin, island.xmax, island.ymin, island.ymax),
                outerclip=options.outerclip,
                bkg=island.bkg,
                rms=island.rms,
                wcshelper=wcshelper,
            )
        )
    return sources


# The two steps of fit_island that can be replaced, which it takes as arguments.
# The initial guess gives the model of an island, or None if it has nothing to
# fit. The conversion takes the island, the result of the fit, the fitted
# model and the flags to add, and gives the sources. Both get the options and
# the WCS helper as well.
InitialGuess = Callable[[Island, FitOptions, WCSHelper], lmfit.Parameters | None]
Conversion = Callable[
    [
        Island,
        lmfit.minimizer.MinimizerResult | DummyLM,
        lmfit.Parameters,
        int,
        FitOptions,
        WCSHelper,
    ],
    list[ComponentSource | IslandSource],
]


def fit_island(
    island: Island,
    options: FitOptions,
    wcshelper: WCSHelper,
    guess: InitialGuess = guess_island,
    convert: Conversion = island_sources,
) -> list[ComponentSource | IslandSource]:
    """
    Find the components of an island and fit them: the initial guess, the fit
    of the pixels, and the conversion to sources.

    Parameters
    ----------
    island : :class:`Island`
      The island to fit.

    options : :class:`FitOptions`
      How to fit it.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the beam and the sky coordinates.

    guess : function
      The initial guess: the model of an island, with the values to start
      from, or None if there is nothing to fit. :func:`guess_island` if it
      is not given.

    convert : function
      The conversion of the fit to sources. :func:`island_sources` if it is
      not given.

    Returns
    -------
    sources : list
      The components of the island, and the island itself if the options
      have doislandflux. Empty if no component was found.
    """
    idata, rms, pixbeam = island.data, island.rms, island.pixbeam
    is_flag = 0

    logger.debug("=====")
    logger.debug(f"Island ({island.number})")

    params = guess(island, options, wcshelper)
    guessed_params = [params]

    # POC here which allows for multiple guesses to  be made
    # # create another guess which is just one less component
    # n_components = 0
    # if params is not None:
    #     n_components = params["components"].value
    # if n_components > 1:
    #     less_params = copy.deepcopy(params)
    #     prefix = f"c{n_components-1}_"
    #     # delete the last component
    #     for k in list(less_params.keys()):
    #         if prefix in k:
    #             del less_params[k]
    #     less_params["components"].value = n_components - 1
    #     guessed_params.append(less_params)

    # the sources of each guess, with the scatter of the residual of its fit
    guessed_sources: list[tuple[float, list[ComponentSource | IslandSource]]] = []
    for params in reversed(guessed_params):
        # islands at the edge of a region of nans
        # result in no components
        if params is None or params["components"].value < 1:
            continue

        logger.debug(f"Rms is {np.shape(rms)}")
        logger.debug(f"Isle is {np.shape(idata)}")
        logger.debug(f" of which {sum(np.isnan(idata).ravel() * 1)} are masked")

        # Check that there is enough data to do the fit
        mx, my = np.where(np.isfinite(idata))
        non_blank_pix = len(mx)
        free_vars = len([1 for a in params.keys() if params[a].vary])
        result: lmfit.minimizer.MinimizerResult | DummyLM
        if non_blank_pix < free_vars or free_vars == 0:
            logger.debug(
                f"Island {island.number} doesn't have enough pixels to fit the given model"
            )
            logger.debug(f"non_blank_pix {non_blank_pix}, free_vars {free_vars}")
            result = DummyLM()
            model = params
            is_flag |= flags.NOTFIT
        else:
            logger.debug(
                f"C({len(mx)},{len(my)},{pixbeam.a * FWHM2CC},{pixbeam.b * FWHM2CC},{pixbeam.pa})"
            )
            errs = np.nanmax(rms)
            logger.debug("Initial params")
            logger.debug(params.pretty_repr(oneline=False))
            # Model is the fitted parameters, with their uncertainties
            fit = fit_pixels(
                idata, params, pixbeam=pixbeam, noise=errs, docov=options.docov
            )
            result, model = fit.result, fit.model
            if not fit.result.errorbars:
                is_flag |= flags.FITERR

            if options.dobias and options.docov:
                x, y = np.indices(idata.shape)
                acf = elliptical_gaussian(
                    x,
                    y,
                    1,
                    0,
                    0,
                    pixbeam.a * FWHM2CC * NOISE_CORRELATION,
                    pixbeam.b * FWHM2CC * NOISE_CORRELATION,
                    pixbeam.pa,
                )
                bias_correct(model, idata, acf=acf * errs**2)

            if not fit.result.success:
                is_flag |= flags.FITERR

        logger.debug("Final params")
        logger.debug(model.pretty_repr(oneline=False))

        # convert the fitting results to a list of sources [and islands]
        sources = convert(island, result, model, is_flag, options, wcshelper)
        guessed_sources.append((float(np.std(result.residual)), sources))

    # choose the sources of the guess with the least residual, and the first
    # of them if there are several
    best_sources: list[ComponentSource | IslandSource] = []
    if len(guessed_sources) > 0:
        best_measure, best_sources = guessed_sources[0]
        for measure, sources in guessed_sources:
            if measure < best_measure:
                best_measure, best_sources = measure, sources

    return best_sources


def fit_batch(
    islands: Sequence[Island], options: FitOptions, wcshelper: WCSHelper
) -> list[list[ComponentSource | IslandSource]]:
    """
    Fit some islands, one after the other, with :func:`fit_island`. This is
    what an executor runs for :func:`fit_islands`, so its arguments and what
    it returns can be pickled.

    Parameters
    ----------
    islands : list
      The islands to fit.

    options : :class:`FitOptions`
      How to fit them.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the beam and the sky coordinates.

    Returns
    -------
    sources : list
      The sources of each island, in the order of the islands. An island gives
      none if no component was found in it, or if its model has a value that
      is not finite.
    """
    sources = []
    for island in islands:
        try:
            sources.append(fit_island(island, options, wcshelper))
        except AegeanNaNModelError:
            sources.append([])
    return sources


def fit_islands(
    islands: Sequence[Island],
    options: FitOptions,
    wcshelper: WCSHelper,
    executor: Executor | None = None,
    batch: int = 100,
    progress: Callable[[int], object] | None = None,
) -> list[list[ComponentSource | IslandSource]]:
    """
    Fit islands, in batches that an executor runs if one is given.

    No executor is made here. The fits of a process pool take a third to a
    fifth of the time with 4 to 8 processes, and a pool takes about 2 seconds
    to start, so it is of use for more than about 500 islands. A thread pool
    is of no use, as the fit is Python. On a worker of dask, which cannot start
    processes, the executor of dask is the one to give.

    Parameters
    ----------
    islands : list
      The islands to fit.

    options : :class:`FitOptions`
      How to fit them.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
      For the beam and the sky coordinates. It is sent with every batch.

    executor : :class:`concurrent.futures.Executor`
      What runs the batches. Without one they are run here, one after the
      other.

    batch : int
      The number of islands of a batch. The time does not depend much on it.

    progress : function
      Called with the number of islands of each batch that is done.

    Returns
    -------
    sources : list
      The sources of each island, in the order of the islands, as
      :func:`fit_batch` gives them. They are the sources of a fit without an
      executor. From other processes their measurements can differ in the
      last digits: the fluxes by 1e-14 of their value on Linux, and the sky
      coordinates by up to 1e-7, as the WCS helper is not exactly the same
      after it was sent to another process. A process with another number of
      threads for linear algebra, as a worker of dask has one, gives other
      last digits to the fit of an island of more than about a hundred
      pixels, and a blend that is close to degenerate makes more of them: up
      to 3e-4 of an uncertainty in the test image.
    """
    if batch < 1:
        raise ValueError(f"a batch of {batch} islands")
    batches = [islands[i : i + batch] for i in range(0, len(islands), batch)]
    sources: list[list[ComponentSource | IslandSource]] = []

    if executor is None:
        for part in batches:
            sources += fit_batch(part, options, wcshelper)
            if progress is not None:
                progress(len(part))
        return sources

    futures = [executor.submit(fit_batch, part, options, wcshelper) for part in batches]
    try:
        # in the order of the islands, whichever batch is done first
        for part, future in zip(batches, futures):
            sources += future.result()
            if progress is not None:
                progress(len(part))
    finally:
        # after an error the other batches are of no use
        for future in futures:
            future.cancel()
    return sources


def process_pool(cores: int) -> ProcessPoolExecutor | None:
    """
    A pool of processes to fit islands with: an executor for
    :func:`fit_islands`, which the caller has to shut down. It takes about 2
    seconds to start and to warm up.

    The processes are spawned and not forked, as BANE and numba start threads,
    and the fork of a process with threads can hang. A program that calls this
    therefore needs the usual guard of its main module.

    Returns
    -------
    pool : :class:`concurrent.futures.ProcessPoolExecutor`
      None, with a warning, in a process that cannot start others: a daemon,
      which the workers of dask are. There the executor of dask is the one to
      fit with.
    """
    if multiprocessing.current_process().daemon:
        logger.warning(
            "This process is a daemon, which cannot start others, so there is "
            "no pool of processes. On a worker of dask, use the executor of dask"
        )
        return None
    return ProcessPoolExecutor(cores, mp_context=multiprocessing.get_context("spawn"))
