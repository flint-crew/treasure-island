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


# The ways to guess the components of an island that are used if none are
# named: see INITIALISERS, which has the function of each. The peaks alone are
# the one guess that an island always had. The others are for the user to ask
# for, as the choice between their fits is not yet good enough to be made for
# every image: see fit_island
DEFAULT_INITIALISERS = ("peaks",)

# A local maximum is prominent if it stands this far above the saddle that
# joins it to a higher maximum, in units of the noise
PROMINENCE = 3.0

# the mixture of gaussians of an island is made for one to this many components
MIXTURE_COMPONENTS = 3

# and no gaussian of a mixture has an axis of less than this part of the beam
MIXTURE_FLOOR = 0.85

# A fit is chosen over one that was made before it only if its score is better
# by this much. Two fits that end at the same model differ by far less, and it
# is the earlier of them that is kept on every machine
MIN_IMPROVEMENT = 0.1

# A gaussian is not expected to be like a source to better than this part of
# its flux at a pixel: the beam is not quite a gaussian, and neither is a
# source that is resolved. A residual of that size is no reason for a
# component more. Without it the brightest source of the test image, of 260
# sigma, is split in two, as one gaussian leaves 6% of its peak. With it two
# bright sources that are closer than about 0.8 of a beam are not told from
# one, as the one that they make is that near to a gaussian. With more of it
# two sources of 20 sigma that are a beam apart are not told from one either
MODEL_ERROR = 0.04

# A component with the shape of the beam counts for this many parameters in
# the score of a fit, where one whose shape is fitted counts for six: see
# as_points. Three are fitted for it, its amplitude and its place. The half
# more is a preference for one source over two where the pixels do not say
# which it is. With 3, a faint source that is somewhat longer than the beam is
# taken for two in 20 to 40% of islands. With 4, two faint sources that have a
# maximum each are taken for one in 15 to 35%
POINT_PARAMETERS = 3.5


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
    # The ways to guess the components of an island, as names of INITIALISERS.
    # Each guess is fitted, and the fit with the best score is the one that
    # is kept: see fit_island
    initialisers: tuple[str, ...] = DEFAULT_INITIALISERS

    def __post_init__(self) -> None:
        # one name, or a list of them, is the tuple of names from here on
        object.__setattr__(self, "initialisers", initialiser_names(self.initialisers))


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
    weights: NDArray[np.float64] | None = None,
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

    weights : 2d-array
        What the fit weights the pixels with, as :func:`pixel_weights` gives
        it for these pixels. It is made here if it is not given. It is the
        same for every model of an island, and takes as long as a fit to make.
    """
    # B is what the fit weights the pixels with, see fitting.Bmatrix
    B = None
    if docov:
        B = pixel_weights(data, pixbeam) if weights is None else weights
    result, _ = do_lmfit(data, params, B=B)
    # the uncertainties, for which the fit has to know the noise. They are made
    # with B, as the fit was
    model = covar_errors(result.params, data, errs=noise, B=B)
    return PixelFit(result=result, model=model)


def pixel_weights(data: NDArray[np.floating], pixbeam: Beam) -> NDArray[np.float64]:
    """
    What a fit with the covariance weights the pixels of an island with: the
    matrix B of :func:`AegeanTools.fitting.Bmatrix`, for the correlation that
    :func:`noise_correlation` gives.
    """
    return Bmatrix(noise_correlation(data, pixbeam))


def pixel_loss(pixbeam: Beam) -> float:
    """
    How much higher the peak of a source with the shape of the beam can be
    than its brightest pixel. That pixel is the one that the peak is in, so
    its centre is half a pixel from the peak along each axis at most, which
    is at a corner. The value there is least if the corner is along the minor
    axis: 12% under the peak for a beam of 3.5 pixels, and 5.7% for one of 5.
    """
    sigma = pixbeam.b * FWHM2CC
    return math.exp(0.25 / sigma**2)


def add_component(
    params: lmfit.Parameters,
    number: int,
    *,
    peak: float,
    xo: float | np.integer[Any],
    yo: float | np.integer[Any],
    rms: float,
    pixbeam: Beam,
    shape: tuple[int, ...],
    innerclip: float,
    outerclip: float,
    flag: int,
    fitted: bool,
    start: tuple[float, float, float, float] | None = None,
) -> None:
    """
    Add one component to the model of an island, with the limits of each of
    its parameters. Every initial guess is made with this, so that a fit has
    the same limits whichever guess it started from.

    Parameters
    ----------
    params : :class:`lmfit.Parameters`
      The model, which the component is added to.

    number : int
      The number of the component within the island, from 0.

    peak : float
      The value of the pixel that the component is at. The limits of the
      amplitude are made from it: up to 5% above it, or :func:`pixel_loss`
      if that is more, and innerclip times the noise, and down to 0.95 of
      outerclip times the noise.

    xo, yo : float
      Where the component starts, in pixels of the island. It can move by
      half of the diagonal of the beam along each axis.

    rms : float
      The noise at the component.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
      The beam at the component, in pixels. The axes of the component can be
      0.8 of the minor axis of the beam at least, and as long as the diagonal
      of the box of the island at most.

    shape : (int, int)
      The shape of the box of the island.

    innerclip, outerclip : float
      Inner and outer level for clipping (sigmas).

    flag : int
      The flags of the component. With FIXED2PSF its shape is not fitted.

    fitted : bool
      False for a component that is not fitted at all.

    start : (float, float, float, float)
      The amplitude, the two axes as sigmas in pixels and the position angle
      in degrees that the component starts from. They are brought within
      the limits. If not given the component starts as the beam, with the
      value of its pixel.
    """
    # The amplitude can be above the value of the pixel, as the peak of a
    # source is not at the centre of its pixel: by 5%, or by what a source
    # with the shape of the beam loses when its peak is at the corner of a
    # pixel if that is more, and by (innerclip) sigma for the noise
    # note: when innerclip is 400 this becomes rather stupid
    above = max(1.05, pixel_loss(pixbeam))
    if peak > 0:
        amp_min, amp_max = (
            0.95 * min(outerclip * rms, peak),
            peak * above + innerclip * rms,
        )
    else:
        amp_max, amp_min = (
            0.95 * max(-outerclip * rms, peak),
            peak * above - innerclip * rms,
        )

    # set a square limit based on the size of the pixbeam
    xo_lim = 0.5 * np.hypot(pixbeam.a, pixbeam.b)
    yo_lim = xo_lim

    yo_min, yo_max = yo - yo_lim, yo + yo_lim

    xo_min, xo_max = xo - xo_lim, xo + xo_lim

    # the size of the island
    xsize = shape[0]
    ysize = shape[1]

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
    amp = peak

    if start is not None:
        # somewhat within the limits, as a fit that starts at one stays there
        amp, sx, sy, theta = start
        margin = 0.02 * (amp_max - amp_min)
        amp = float(np.clip(amp, amp_min + margin, amp_max - margin))
        margin = 0.02 * (sy_max - sy_min)
        sy = float(np.clip(sy, sy_min + margin, sy_max - 2 * margin))
        sx = float(np.clip(max(sx, sy * 1.01), sx_min + margin, sx_max - margin))

    if logger.isEnabledFor(logging.DEBUG):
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
        logger.debug(f" - fit?  {fitted}")

    # TODO: figure out how incorporate the circular constraint on sx/sy
    prefix = f"c{number}_"
    params.add(prefix + "amp", value=amp, min=amp_min, max=amp_max, vary=fitted)
    params.add(
        prefix + "xo",
        value=xo,
        min=float(xo_min),
        max=float(xo_max),
        vary=fitted,
    )
    params.add(
        prefix + "yo",
        value=yo,
        min=float(yo_min),
        max=float(yo_max),
        vary=fitted,
    )

    if flag & flags.FIXED2PSF > 0:
        psf_vary = False
    else:
        psf_vary = fitted
    params.add(prefix + "sx", value=sx, min=sx_min, max=sx_max, vary=psf_vary)
    params.add(prefix + "sy", value=sy, min=sy_min, max=sy_max, vary=psf_vary)
    params.add(prefix + "theta", value=theta, vary=psf_vary)
    params.add(prefix + "flags", value=flag, vary=False)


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

        a, b, pa = wcshelper.get_psf_pix2pix(yo + origin[0], xo + origin[1])
        if not (np.all(np.isfinite((a, b, pa)))):
            logger.debug(" Summit has invalid WCS/Beam - Skipping.")
            continue

        # check to see if we are going to fit this component
        if max_summits is not None:
            maxxed = i >= max_summits
        else:
            maxxed = False

        # components that are not fit need appropriate flags
        if maxxed:
            summit_flag |= flags.NOTFIT
            summit_flag |= flags.FIXED2PSF

        add_component(
            params,
            i,
            peak=amp,
            xo=xo,
            yo=yo,
            rms=rmsimg[xo, yo],
            pixbeam=Beam(a, b, pa),
            shape=data.shape,
            innerclip=innerclip,
            outerclip=outerclip,
            flag=summit_flag,
            fitted=not maxxed,
        )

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


def guess_peaks(
    island: Island, options: FitOptions, wcshelper: WCSHelper
) -> list[lmfit.Parameters]:
    """
    A component at every local maximum of the island: :func:`guess_island`.
    This was the only guess before there were several, and it is the one that
    is used if no initialisers are named.
    """
    params = guess_island(island, options, wcshelper)
    return [] if params is None else [params]


def island_sign(data: NDArray[np.floating]) -> float:
    """-1 for an island of negative pixels, which has minima for summits, and 1"""
    return -1.0 if np.nanmax(data) < 0 else 1.0


def island_summits(island: Island, options: FitOptions) -> NDArray[np.bool_]:
    """
    The pixels of an island that :func:`initial_parameters` takes for its
    summits: the local maxima of the image that are above the flood clip, or
    the minima for an island of negative pixels. An island of a few pixels is
    one summit there whatever its maxima, so this is not for such an island.
    """
    sign = island_sign(island.data)
    return (island.curvature == -sign) & (
        sign * island.data - options.outerclip * island.rms > 0
    )


def prominences(values: NDArray[np.floating]) -> NDArray[np.float64]:
    """
    How far each local maximum of an island stands above the saddle that joins
    it to a higher maximum.

    Parameters
    ----------
    values : 2d-array
      The pixels of the island, and blank for those that are not of it.

    Returns
    -------
    prominence : 2d-array
      At each local maximum, its height above the highest saddle on a way to
      a higher pixel. It is infinite at the highest maximum of the island,
      and blank at a pixel that is not a maximum.

    Notes
    -----
    The pixels are taken from the highest down. A pixel with no neighbour that
    was taken before it is a maximum, and starts a region. A pixel that touches
    two regions is the saddle between them: the region with the lower maximum
    ends there and becomes part of the other. A pixel has eight neighbours, as
    it does for the local maxima of the image.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    nx, ny = values.shape
    order = np.argsort(-flat, kind="stable")
    order = order[np.isfinite(flat[order])]
    # the maximum of the region that a pixel is in, through its parents
    parent = np.full(flat.size, -1, dtype=np.int64)
    prominence = np.full(flat.size, np.nan)

    def find(pixel: int) -> int:
        root = pixel
        while parent[root] != root:
            root = parent[root]
        while parent[pixel] != root:
            parent[pixel], pixel = root, parent[pixel]
        return root

    for pixel in order.tolist():
        x, y = divmod(pixel, ny)
        roots = set()
        for i in range(max(x - 1, 0), min(x + 2, nx)):
            for j in range(max(y - 1, 0), min(y + 2, ny)):
                neighbour = i * ny + j
                if parent[neighbour] >= 0:
                    roots.add(find(neighbour))
        if not roots:
            parent[pixel] = pixel
            prominence[pixel] = np.inf
            continue
        # the higher maximum, and the first of them in the image if they are equal
        top = min(roots, key=lambda root: (-flat[root], root))
        parent[pixel] = top
        for root in roots:
            if root != top:
                prominence[root] = flat[root] - flat[pixel]
                parent[root] = top
    return prominence.reshape(values.shape)


def guess_prominent(
    island: Island, options: FitOptions, wcshelper: WCSHelper
) -> list[lmfit.Parameters]:
    """
    A component at every local maximum of the island that is prominent: one
    that stands PROMINENCE times the noise or more above the saddle that joins
    it to a higher maximum. The highest maximum always has a component.

    The noise gives a source that is wider than the beam many local maxima,
    and :func:`guess_peaks` gives each of them a component. Few of them are
    prominent. There is no guess if every maximum is prominent, as that is
    the guess of the peaks.
    """
    data, rms = island.data, island.rms
    sign = island_sign(data)
    summits = island_summits(island, options)
    if np.count_nonzero(summits) < 2:
        return []
    # a summit that is not a maximum of the island by itself, as it is on a
    # plateau, has no prominence and is kept
    kept = summits & ~(prominences(sign * data) < PROMINENCE * rms)
    if np.count_nonzero(kept) == np.count_nonzero(summits):
        return []
    curve = np.zeros(island.curvature.shape, dtype=np.int8)
    curve[kept] = -int(sign)
    params = initial_parameters(
        data=data,
        rmsimg=rms,
        curve=curve,
        innerclip=options.innerclip,
        outerclip=options.outerclip,
        origin=(island.xmin, island.ymin),
        max_summits=options.max_summits,
        wcshelper=wcshelper,
    )
    return [] if params is None else [params]


def gaussian_axes(sx: float, sy: float, theta: float) -> NDArray[np.float64]:
    """
    The two axes of a gaussian as the columns of a matrix, each one sigma
    long: the major axis, which is along (cos theta, sin theta), and the minor
    axis. The matrix times its transpose is the covariance of the gaussian.
    """
    angle = math.radians(theta)
    cos, sin = math.cos(angle), math.sin(angle)
    return np.array([[cos, -sin], [sin, cos]]) * np.array([sx, sy])


def beam_axes(pixbeam: Beam) -> NDArray[np.float64]:
    """
    :func:`gaussian_axes` of the beam, in pixels. This matrix takes a place in
    units of the beam, in which the beam is a circle with a sigma of 1, to
    that place in pixels, and its inverse takes it back. What is said of a
    source in units of the beam, such as that it is no wider than the beam or
    that two of them are half a beam apart, is so along every direction,
    whatever the shape of the beam is.
    """
    return gaussian_axes(pixbeam.a * FWHM2CC, pixbeam.b * FWHM2CC, pixbeam.pa)


def mixture(
    weights: NDArray[np.floating], k: int, pixbeam: Beam, steps: int = 50
) -> list[tuple[float, float, float, float, float, float]] | None:
    """
    The k gaussians that together are most like the flux of an island, where
    each pixel counts as much as the flux that it has.

    Parameters
    ----------
    weights : 2d-array
      The flux of each pixel of the island, and zero where it has none.

    k : int
      The number of gaussians.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
      The beam in pixels. The gaussians start with its shape, and none is
      narrower than MIXTURE_FLOOR of it along any direction.

    steps : int
      The most steps of expectation maximisation.

    Returns
    -------
    components : list or None
      (amp, xo, yo, sx, sy, theta) of each gaussian, the brightest first, as
      :func:`AegeanTools.fitting.elliptical_gaussian` takes them. None if the
      island has no flux, or if one of the gaussians ends with none of it.

    Notes
    -----
    One gaussian has the moments of the island: its centroid and its second
    moments. For more of them these are the steps of expectation maximisation
    for a mixture of gaussians: each pixel is shared between the gaussians in
    proportion to what each has at that pixel, and each gaussian then gets
    the moments of its share. Where the steps end depends on where they start,
    so they are made from two starts, and the end that is most like the flux
    of the island is kept. One start is a row along the major axis of the
    island, which is where the components of a blend of equals are. The other
    is the brightest pixel, and then the brightest of what is left when a
    source with the shape of the beam is taken away there, which is where a
    faint source next to a bright one is.

    The steps are made in units of the beam: see :func:`beam_axes`. There the
    beam is a circle, so that the least width of a gaussian, the shape that
    it starts with and the source that is taken away are those of the beam
    along every direction, also for a beam that is not round.

    This counts the flux of the pixels, where the search for maxima compares
    neighbours, so that it does not follow the noise from pixel to pixel, and
    it can find a component that has no maximum of its own. It does not say
    how many components there are: that is for the fits of each number to
    show. Its gaussians are too small, as the island has only the pixels
    above the clip, which is of no account for where a fit starts.
    """
    xs, ys = np.where(np.nan_to_num(weights) > 0)
    w = weights[xs, ys].astype(np.float64)
    total = w.sum()
    if len(w) < 2 or not total > 0:
        return None
    # the places of the pixels in units of the beam, where its sigma is 1
    axes = beam_axes(pixbeam)
    points = np.stack([xs, ys], axis=1).astype(np.float64) @ np.linalg.inv(axes).T
    floor = MIXTURE_FLOOR**2

    def moments(
        share: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The centroid and the covariance of a share of the flux"""
        mean = share @ points / share.sum()
        offsets = points - mean
        covariance = (offsets * share[:, None]).T @ offsets / share.sum()
        values, vectors = np.linalg.eigh(covariance)
        return mean, (vectors * np.maximum(values, floor)) @ vectors.T

    Gaussians = tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], list[float]]

    def densities(gaussians: Gaussians) -> NDArray[np.float64]:
        """What each gaussian has at each pixel, as a share of its own flux"""
        density = np.empty((k, len(w)))
        for j, (mean, covariance, fraction) in enumerate(zip(*gaussians)):
            offsets = points - mean
            inverse = np.linalg.inv(covariance)
            exponent = np.einsum("ni,ij,nj->n", offsets, inverse, offsets)
            density[j] = fraction * np.exp(-0.5 * exponent)
            density[j] /= np.sqrt(np.linalg.det(covariance))
        return density

    def maximise(gaussians: Gaussians) -> tuple[Gaussians, float] | None:
        """The gaussians after the steps, and how like the flux they are"""
        means, covariances, fractions = gaussians
        for _ in range(steps):
            density = densities((means, covariances, fractions))
            norm = density.sum(axis=0)
            norm[norm <= 0] = np.finfo(np.float64).tiny
            moved = 0.0
            for j in range(k):
                share = w * density[j] / norm
                if not share.sum() > 1e-6 * total:
                    return None
                fractions[j] = share.sum() / total
                mean, covariances[j] = moments(share)
                # in pixels
                moved = max(moved, float(np.abs(axes @ (mean - means[j])).max()))
                means[j] = mean
            if moved < 1e-3:
                break
        norm = densities((means, covariances, fractions)).sum(axis=0)
        norm[norm <= 0] = np.finfo(np.float64).tiny
        return (means, covariances, fractions), float(w @ np.log(norm))

    mean, covariance = moments(w)
    means, covariances, fractions = [mean], [covariance], [1.0]
    if k > 1:
        # in a row along the major axis of the island
        values, vectors = np.linalg.eigh(covariance)
        major = vectors[:, 1] * np.sqrt(values[1])
        spread = 0.8 if k == 2 else 1.2
        starts: list[Gaussians] = [
            (
                [mean + step * spread * major for step in np.linspace(-1, 1, k)],
                [np.eye(2) for _ in range(k)],
                [1.0 / k] * k,
            )
        ]
        # and at the brightest pixel, then at the brightest of what is left
        # when a source with the shape of the beam is taken away there, and
        # so on: this is where a faint source next to a bright one is
        left = w.copy()
        places, heights = [], []
        for _ in range(k):
            top = int(np.argmax(left))
            if not left[top] > 0:
                break
            places.append(points[top].copy())
            heights.append(float(left[top]))
            apart = np.square(points - points[top]).sum(axis=1)
            left = np.clip(left - left[top] * np.exp(-0.5 * apart), 0, None)
        if len(places) == k:
            starts.append(
                (
                    places,
                    [np.eye(2) for _ in range(k)],
                    [height / sum(heights) for height in heights],
                )
            )
        ended = [end for end in map(maximise, starts) if end is not None]
        if not ended:
            return None
        (means, covariances, fractions), _ = max(ended, key=lambda end: end[1])

    components = []
    for mean, covariance, fraction in zip(means, covariances, fractions):
        # back to pixels
        xo, yo = axes @ mean
        values, vectors = np.linalg.eigh(axes @ covariance @ axes.T)
        sx, sy = math.sqrt(values[1]), math.sqrt(values[0])
        # the major axis is along (cos theta, sin theta)
        theta = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))
        amp = fraction * total / (2 * math.pi * sx * sy)
        components.append((amp, float(xo), float(yo), sx, sy, theta))
    if not np.all(np.isfinite(components)):
        return None
    return sorted(components, key=lambda component: -component[0])


def guess_mixture(
    island: Island, options: FitOptions, wcshelper: WCSHelper
) -> list[lmfit.Parameters]:
    """
    A guess of one component, of two and so on to MIXTURE_COMPONENTS, each
    from the mixture of that many gaussians that is most like the flux of the
    island: see :func:`mixture`.

    The guess of one component starts at the centroid of the island with the
    shape of its moments, where :func:`guess_peaks` starts at its highest
    pixel with the shape of the beam. The guesses of more components are for
    a blend, whose components need not each have a local maximum.

    There is no guess for an island that is too small for the shape of a
    component to be fitted, and none of more components than max_summits, or
    than the pixels of the island can fit. There is none either for an island
    that the peaks give no component: one without a summit that reaches the
    seed clip.

    A guess with two components that are closer than the mixture puts the two
    halves of a single source is not made, as it is that source once more.
    Each gaussian is MIXTURE_FLOOR of the beam wide at least, so the two that
    make up a source with the shape of the beam are 0.45 of its FWHM apart at
    most. The components of a blend that can be told from one source are
    further apart than that.

    An island that is no wider than the beam along any direction is one source
    with its shape, and gets the guess of one component only. Both this and
    how far apart two components are is measured in units of the beam, see
    :func:`beam_axes`, so that it is the same for a beam that is not round.
    """
    data, rms = island.data, island.rms
    finite = np.isfinite(data)
    pixels = int(np.count_nonzero(finite))
    # such an island gets one component with the shape of the beam, which is
    # the guess of the peaks: see initial_parameters
    if min(data.shape) <= 2 or pixels <= 6:
        return []
    seeds = island_summits(island, options) & (np.abs(data) >= options.innerclip * rms)
    if not np.any(seeds):
        return []
    sign = island_sign(data)
    weights = np.where(finite, sign * data, 0.0).clip(min=0)
    # from pixels to units of the beam, where its sigma is 1
    to_beams = np.linalg.inv(beam_axes(island.pixbeam))
    # two gaussians with a variance of floor**2 each, d apart, have a variance
    # of floor**2 + (d / 2)**2 along the line between them, which is 1 for
    # the beam
    closest = 2 * math.sqrt(1 - MIXTURE_FLOOR**2)
    single = False

    guesses = []
    for k in range(1, MIXTURE_COMPONENTS + 1):
        if options.max_summits is not None and k > options.max_summits:
            break
        # a component has six parameters
        if 6 * k > pixels:
            break
        components = mixture(weights, k, island.pixbeam)
        if components is None:
            continue
        # An island that is no wider than the beam along any direction is one
        # source with its shape, whose halves would be too close: the
        # mixtures of more components are not worth making. The island of
        # such a source is in fact smaller than the beam, as it has only the
        # pixels above the clip. The norm is the longest axis of the
        # gaussian, in units of the beam
        if k == 1:
            widest = np.linalg.norm(to_beams @ gaussian_axes(*components[0][3:]), 2)
            single = bool(widest <= 1)
        places = np.array([component[1:3] for component in components]) @ to_beams.T
        apart = np.hypot(*(places[:, None, :] - places[None, :, :]).transpose(2, 0, 1))
        if k > 1 and apart[~np.eye(k, dtype=bool)].min() <= closest:
            continue
        params = lmfit.Parameters()
        for number, (amp, xo, yo, sx, sy, theta) in enumerate(components):
            # the pixel that the component is at, for its limits
            x = int(np.clip(round(xo), 0, data.shape[0] - 1))
            y = int(np.clip(round(yo), 0, data.shape[1] - 1))
            if not finite[x, y]:
                break
            add_component(
                params,
                number,
                peak=float(data[x, y]),
                xo=xo,
                yo=yo,
                rms=float(rms[x, y]),
                pixbeam=island.pixbeam,
                shape=data.shape,
                innerclip=options.innerclip,
                outerclip=options.outerclip,
                flag=0,
                fitted=True,
                start=(sign * amp, sx, sy, theta),
            )
        else:
            params.add("components", value=k, vary=False)
            guesses.append(params)
        if single:
            break
    return guesses


# A way to guess the components of an island gives any number of guesses, each
# the model of the island with the values to start from
Initialiser = Callable[[Island, FitOptions, WCSHelper], list[lmfit.Parameters]]

INITIALISERS: dict[str, Initialiser] = {
    "peaks": guess_peaks,
    "prominent": guess_prominent,
    "mixture": guess_mixture,
}


def initialiser_names(names: Sequence[str] | str | None) -> tuple[str, ...]:
    """
    The names of the initialisers to use, which are DEFAULT_INITIALISERS if
    none are given. A name that is not of INITIALISERS is a ValueError, as it
    is to give no name at all.
    """
    if names is None:
        return DEFAULT_INITIALISERS
    if isinstance(names, str):
        names = (names,)
    unknown = [name for name in names if name not in INITIALISERS]
    if unknown or len(names) == 0:
        raise ValueError(
            f"initialisers {tuple(names)!r}: one or more of "
            f"{sorted(INITIALISERS)} is needed"
        )
    return tuple(names)


def component_starts(params: lmfit.Parameters) -> NDArray[np.float64]:
    """Where each component of a model starts, as rows of (xo, yo)"""
    return np.array(
        [
            (params[f"c{i}_xo"].value, params[f"c{i}_yo"].value)
            for i in range(int(params["components"].value))
        ],
        dtype=np.float64,
    ).reshape(-1, 2)


def same_start(one: lmfit.Parameters, other: lmfit.Parameters) -> bool:
    """
    Whether two guesses have as many components, each within a pixel of a
    component of the other. Their fits end at the same model, so that only
    one of them is fitted.
    """
    here, there = component_starts(one), component_starts(other)
    if len(here) != len(there):
        return False
    apart = np.hypot(*(here[:, None, :] - there[None, :, :]).transpose(2, 0, 1))
    return bool(np.all(apart.min(axis=0) <= 1) and np.all(apart.min(axis=1) <= 1))


def island_guesses(
    island: Island, options: FitOptions, wcshelper: WCSHelper
) -> list[lmfit.Parameters]:
    """
    The guesses of every initialiser of the options, in their order, without
    those that start where an earlier guess does: see :func:`same_start`.

    An island that none of them has a guess for gets the guess of the peaks.
    The other initialisers have none for an island that the peaks say all
    there is to say of, such as one of a few pixels, or one whose maxima are
    all prominent. So every island that the peaks find a component in is
    fitted, whichever initialisers are named.
    """
    guesses: list[lmfit.Parameters] = []
    for name in options.initialisers:
        for params in INITIALISERS[name](island, options, wcshelper):
            if params["components"].value < 1:
                continue
            if not any(same_start(params, earlier) for earlier in guesses):
                guesses.append(params)
    if not guesses and "peaks" not in options.initialisers:
        guesses = [
            params
            for params in guess_peaks(island, options, wcshelper)
            if params["components"].value >= 1
        ]
    return guesses


def pixels_per_element(pixbeam: Beam) -> float:
    """
    The number of pixels that count as one measurement of the noise, which is
    correlated between pixels: see :func:`noise_correlation`. It is the sum,
    over the pixels, of the square of the correlation of one pixel with each
    of them, and 1 at least.
    """
    sx = pixbeam.a * FWHM2CC * NOISE_CORRELATION
    sy = pixbeam.b * FWHM2CC * NOISE_CORRELATION
    return max(math.pi * sx * sy, 1.0)


def parameter_cost(pixels: int, pixbeam: Beam) -> float:
    """
    What each free parameter of a model adds to its score: the logarithm of
    the number of measurements, as for the Bayesian information criterion,
    and 2 at least, as for that of Akaike.
    """
    return max(math.log(pixels / pixels_per_element(pixbeam)), 2.0)


def model_score(
    residual: NDArray[np.floating],
    noise: float,
    free: float,
    pixbeam: Beam,
    flux: NDArray[np.floating] | None = None,
) -> float:
    """
    How good the fit of a model is for the number of its parameters. The fit
    with the least score is the one to keep.

    Parameters
    ----------
    residual : 1d-array
      The model less the data, at each pixel of the island.

    noise : float
      The noise of the island.

    free : float
      The number of parameters that the fit is charged for: those that were
      fitted, but for a fit of sources with the shape of the beam, see
      :class:`Candidate`.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
      The beam in pixels.

    flux : 1d-array
      The data at each pixel of the island. If it is given, MODEL_ERROR of it
      is added to the noise at that pixel, in quadrature.

    Returns
    -------
    score : float
      chi squared, and :func:`parameter_cost` for each free parameter.

    Notes
    -----
    This is the Bayesian information criterion, for measurements that are not
    independent. A component more always makes the residual smaller, and it is
    worth having only if it does so by more than the noise would let it. How
    much that is depends on how many independent measurements the pixels are.
    The noise is correlated between pixels, so they are fewer than the pixels:
    both chi squared and the number of measurements are divided by
    :func:`pixels_per_element`.

    The residual is the one in the pixels, also for a fit that weighted them
    with the correlation of the noise. The weighted residual would say more if
    the noise is correlated as the fit takes it to be, and it says far too
    much if the noise is less correlated than that: it then prefers three
    components for a point source.

    A bright source is never a gaussian to within the noise, so its residual
    is compared with MODEL_ERROR of its flux as well. That is what limits how
    close two bright sources can be and still be told from one.
    """
    variance: NDArray[np.float64] | float = noise**2
    if flux is not None:
        variance = noise**2 + np.square(MODEL_ERROR * np.asarray(flux, dtype=float))
    chi_squared = float(np.sum(np.square(residual) / variance))
    per_element = pixels_per_element(pixbeam)
    return chi_squared / per_element + free * parameter_cost(len(residual), pixbeam)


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
# fit. With one, it is the only guess of the island, and the initialisers of
# the options are not used. The conversion takes the island, the result of the fit, the fitted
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


def free_parameters(params: lmfit.Parameters) -> int:
    """The number of parameters of a model that are fitted"""
    return len([1 for name in params.keys() if params[name].vary])


def as_points(params: lmfit.Parameters, pixbeam: Beam) -> lmfit.Parameters | None:
    """
    The model of a guess with each of its components as a source with the
    shape of the beam: the amplitude and the place of a component are fitted,
    and its shape is not.

    Parameters
    ----------
    params : :class:`lmfit.Parameters`
      The guess, which is not changed.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
      The beam in pixels.

    Returns
    -------
    points : :class:`lmfit.Parameters` or None
      The model, in which the components are flagged FIXED2PSF. None if no
      component of the guess has a shape that is fitted, as the guess is
      then this model already.

    Notes
    -----
    Most sources have the shape of the beam, and a model of the island should
    not have to pay for the shape of each of them. A component has six
    parameters, three of which are its shape. Two sources of 8 sigma that are
    1.2 beams apart have a maximum each, and one component with a shape can
    be 2.3 beams long and lie over both of them: it leaves less than the
    noise. That is six parameters, where two components are twelve, so by
    the count of the parameters it is always the one component that is kept,
    and the two sources are lost. As points the two are six parameters as
    well, and the pixels decide.
    """
    points = copy.deepcopy(params)
    changed = False
    for number in range(int(params["components"].value)):
        prefix = f"c{number}_"
        if not points[prefix + "sx"].vary:
            continue
        points[prefix + "sx"].set(value=pixbeam.a * FWHM2CC, vary=False)
        points[prefix + "sy"].set(value=pixbeam.b * FWHM2CC, vary=False)
        points[prefix + "theta"].set(value=pixbeam.pa, vary=False)
        flag = int(points[prefix + "flags"].value) | flags.FIXED2PSF
        points[prefix + "flags"].set(value=flag)
        changed = True
    return points if changed else None


@dataclass(frozen=True, eq=False)
class Candidate:
    """A model of an island that is fitted, for the choice between its guesses"""

    # which of the guesses of the island it is a model of
    guess: int
    # what is fitted: the guess, or the guess with its components as points
    params: lmfit.Parameters
    # whether it is the guess as points: see as_points
    points: bool
    # The number of parameters that its score counts. That is the number that
    # is fitted, but POINT_PARAMETERS for each component that was made a point
    counted: float


def island_candidates(
    guesses: Sequence[lmfit.Parameters], pixbeam: Beam
) -> list[Candidate]:
    """
    The models to fit for the guesses of an island, in the order to fit them.

    Each guess is one. If there are more guesses than one, each is another as
    well, with its components as points: see :func:`as_points`. One guess is
    fitted as it is, as there is nothing to choose.

    The models with the fewest counted parameters are first, and of those the
    ones with the fewest components, in the order of the guesses.
    """
    candidates = [
        Candidate(
            guess=number,
            params=params,
            points=False,
            counted=float(free_parameters(params)),
        )
        for number, params in enumerate(guesses)
    ]
    if len(guesses) > 1:
        for number, params in enumerate(guesses):
            points = as_points(params, pixbeam)
            if points is None:
                continue
            made = sum(
                1
                for component in range(int(params["components"].value))
                if params[f"c{component}_sx"].vary
            )
            counted = free_parameters(points) + (POINT_PARAMETERS - 3) * made
            candidates.append(
                Candidate(guess=number, params=points, points=True, counted=counted)
            )
    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.counted,
            candidate.params["components"].value,
        ),
    )


def fit_island(
    island: Island,
    options: FitOptions,
    wcshelper: WCSHelper,
    guess: InitialGuess | None = None,
    convert: Conversion = island_sources,
) -> list[ComponentSource | IslandSource]:
    """
    Find the components of an island and fit them: the initial guesses, the
    fit of the pixels for each, and the conversion of the best fit to sources.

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
      from, or None if there is nothing to fit. It is then the only guess. If
      it is not given the guesses are those of the initialisers of the
      options: see :func:`island_guesses`.

    convert : function
      The conversion of the fit to sources. :func:`island_sources` if it is
      not given.

    Returns
    -------
    sources : list
      The components of the island, and the island itself if the options
      have doislandflux. Empty if no component was found.

    Notes
    -----
    The guesses differ in the number of their components, and in where those
    start. Each is fitted, and the fit with the least :func:`model_score` is
    kept: a fit of more components has to be better by more than its
    parameters cost.

    If there are more guesses than one, each is also fitted with its
    components as sources with the shape of the beam, which count for
    POINT_PARAMETERS each where a component counts for six: see
    :func:`island_candidates`. Two sources then cost about as much as one
    component with a shape, and faint ones are not lost to it. If such a fit
    has the least score, its guess is the one that is kept, and what is
    measured is the fit of that guess with the shapes of its components, as
    for any other island.

    The models are fitted in the order of the parameters that they count,
    the fewest first. One is not fitted if its parameters alone cost as much
    as the score of the best fit so far, as its fit could not be better than
    that one. An island with one guess, as most islands of a single source
    have, is fitted once.
    """
    idata, rms, pixbeam = island.data, island.rms, island.pixbeam

    logger.debug("=====")
    logger.debug(f"Island ({island.number})")

    guesses: list[lmfit.Parameters]
    if guess is None:
        guesses = island_guesses(island, options, wcshelper)
    else:
        only = guess(island, options, wcshelper)
        # islands at the edge of a region of nans
        # result in no components
        guesses = [] if only is None or only["components"].value < 1 else [only]
    if not guesses:
        return []

    logger.debug(f"Rms is {np.shape(rms)}")
    logger.debug(f"Isle is {np.shape(idata)}")
    logger.debug(f" of which {sum(np.isnan(idata).ravel() * 1)} are masked")

    # Check that there is enough data to do the fit
    non_blank_pix = int(np.count_nonzero(np.isfinite(idata)))
    fittable = [
        params for params in guesses if 0 < free_parameters(params) <= non_blank_pix
    ]
    if not fittable:
        params = guesses[0]
        logger.debug(
            f"Island {island.number} doesn't have enough pixels to fit the given model"
        )
        logger.debug(
            f"non_blank_pix {non_blank_pix}, free_vars {free_parameters(params)}"
        )
        return convert(island, DummyLM(), params, flags.NOTFIT, options, wcshelper)

    logger.debug(
        f"C({non_blank_pix},{non_blank_pix},{pixbeam.a * FWHM2CC},{pixbeam.b * FWHM2CC},{pixbeam.pa})"
    )
    errs = np.nanmax(rms)
    cost = parameter_cost(non_blank_pix, pixbeam)
    # made once, for the fits of every guess
    weights = pixel_weights(idata, pixbeam) if options.docov else None

    def fitted(params: lmfit.Parameters) -> PixelFit:
        # Model is the fitted parameters, with their uncertainties
        return fit_pixels(
            idata,
            params,
            pixbeam=pixbeam,
            noise=errs,
            docov=options.docov,
            weights=weights,
        )

    best: PixelFit | None = None
    best_score = np.inf
    chosen: Candidate | None = None
    failure: AegeanNaNModelError | None = None
    # the fit of each guess that was fitted with its shapes, by its number
    with_shapes: dict[int, PixelFit] = {}
    for candidate in island_candidates(fittable, pixbeam):
        # no residual is less than zero, so this fit could not be the better
        if candidate.counted * cost >= best_score - MIN_IMPROVEMENT:
            logger.debug(f"A model of {candidate.counted} parameters is not fitted")
            continue
        logger.debug("Initial params")
        logger.debug(candidate.params.pretty_repr(oneline=False))
        try:
            fit = fitted(candidate.params)
        except AegeanNaNModelError as error:
            failure = error
            continue
        if not candidate.points:
            with_shapes[candidate.guess] = fit
        score = model_score(
            fit.result.residual,
            errs,
            candidate.counted,
            pixbeam,
            flux=idata[np.isfinite(idata)],
        )
        logger.debug(f"A fit of {candidate.counted} parameters has a score of {score}")
        if best is None or score < best_score - MIN_IMPROVEMENT:
            best, best_score, chosen = fit, score, candidate

    if best is None or chosen is None:
        # every guess gave a model that is not finite
        assert failure is not None
        raise failure

    if chosen.points:
        # The points say how many sources there are, and where. What is
        # measured is the fit of their guess with its shapes
        if chosen.guess not in with_shapes:
            try:
                with_shapes[chosen.guess] = fitted(fittable[chosen.guess])
            except AegeanNaNModelError:
                # then the points are the measurement, flagged FIXED2PSF
                logger.debug("The guess of the points has no fit with its shapes")
        best = with_shapes.get(chosen.guess, best)

    result, model = best.result, best.model
    is_flag = 0
    if not result.errorbars:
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

    if not result.success:
        is_flag |= flags.FITERR

    logger.debug("Final params")
    logger.debug(model.pretty_repr(oneline=False))

    # convert the fitting results to a list of sources [and islands]
    return convert(island, result, model, is_flag, options, wcshelper)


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
