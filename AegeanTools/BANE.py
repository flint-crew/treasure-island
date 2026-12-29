#! /usr/bin/env python

"""
This module contains all of the BANE specific code
The function filter_image should be imported from elsewhere and run as is.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from astropy.io import fits
from numba import njit
from numpy.typing import ArrayLike, NDArray

from AegeanTools.logging import logger

from . import __version__, fits_tools
from .fits_tools import compress

__author__ = "Paul Hancock"


# NaNs have to be compared correctly, so only some of the fastmath options are safe
@njit(nogil=True, fastmath={"reassoc", "nsz", "contract"})
def clip_box(
    data: NDArray[np.float64],
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    lo: float,
    hi: float,
    reps: int,
) -> tuple[float, float]:
    """
    Perform sigma clipping on the pixels within a box, ignoring non finite
    values. See :func:`AegeanTools.BANE.sigmaclip`.

    This is where BANE spends most of its time. Instead of making a smaller copy
    of the pixels in each iteration, keep track of the limits that they must be
    within.

    Parameters
    ----------
    data : 2d-array
        The image, as float64.
    r_min, r_max, c_min, c_max : int
        The rows and columns of the box, not including r_max and c_max.
    lo, hi : float
        The negative and positive clipping levels.
    reps : int
        The maximum number of times to clip.

    Returns
    -------
    mean, std : float
        The mean and std of the remaining pixels, nan if there are none.
    """
    # Subtract a typical value from the pixels so that the sums remain accurate
    # when the mean is much larger than the std
    typical = 0.0
    for r in range(r_min, r_max):
        for c in range(c_min, c_max):
            if np.isfinite(data[r, c]):
                typical = data[r, c]
                break
        else:
            continue
        break

    mean = std = np.nan
    lower, upper = -np.inf, np.inf
    prev_valid = -1
    for _ in range(reps + 1):
        valid = 0
        total = total_sq = 0.0
        for r in range(r_min, r_max):
            for c in range(c_min, c_max):
                # this is False for nan and +/-inf
                keep = (data[r, c] > lower) & (data[r, c] < upper)
                diff = data[r, c] - typical if keep else 0.0
                valid += keep
                total += diff
                total_sq += diff * diff

        # stop when there is nothing left, or nothing was clipped
        if valid < 1 or valid == prev_valid:
            break
        prev_valid = valid

        offset = total / valid
        mean = typical + offset
        std = np.sqrt(max(total_sq / valid - offset * offset, 0.0))
        typical = mean
        lower = max(lower, mean - std * lo)
        upper = min(upper, mean + std * hi)

    return mean, std


def sigmaclip(
    arr: ArrayLike, lo: float, hi: float, reps: int = 10
) -> tuple[float, float]:
    """
    Perform sigma clipping on an array, ignoring non finite values.

    During each iteration return an array whose elements c obey:
    mean -std*lo < c < mean + std*hi

    where mean/std are the mean std of the input array.

    Parameters
    ----------
    arr : np.array
        A numpy array of numeric types.
    lo : float
        The negative clipping level.
    hi : float
        The positive clipping level.
    reps : int
        The number of iterations to perform. Default = 3.

    Returns
    -------
    mean : float
        The mean of the array, possibly nan
    std : float
        The std of the array, possibly nan

    Notes
    -----
    Scipy v0.16 now contains a comparable method that will ignore nan/inf
    values.
    """
    data = np.asarray(arr, dtype=np.float64).reshape(1, -1)
    return clip_box(data, 0, 1, 0, data.shape[1], float(lo), float(hi), int(reps))


@njit(nogil=True)
def clip_points(
    start: int,
    stop: int,
    data: NDArray[np.float64],
    rows: NDArray[np.integer[Any]],
    cols: NDArray[np.integer[Any]],
    box_size: tuple[int, int],
    stat: int,
    vals: NDArray[np.float64],
) -> None:
    """
    Sigma clip the boxes around some of the points of a grid.

    Parameters
    ----------
    start, stop : int
        Process the points from start up to stop, counting along the rows.
    data : 2d-array
        The image, as float64.
    rows, cols : 1d-array
        The coordinates of the grid.
    box_size : (int, int)
        The size of the box around each point.
    stat : int
        0 to save the mean of each box, or 1 to save the std.
    vals : 2d-array
        The results for the points are written to this array.
    """
    for point in range(start, stop):
        i, j = point // len(cols), point % len(cols)
        vals[i, j] = clip_box(
            data,
            max(0, rows[i] - box_size[0] // 2),
            min(data.shape[0] - 1, rows[i] + box_size[0] // 2),
            max(0, cols[j] - box_size[1] // 2),
            min(data.shape[1] - 1, cols[j] + box_size[1] // 2),
            3.0,
            3.0,
            10,
        )[stat]


@njit(nogil=True)
def interpolate_rows(
    start: int,
    stop: int,
    vals: NDArray[np.float64],
    rows: NDArray[np.integer[Any]],
    cols: NDArray[np.integer[Any]],
    image: NDArray[np.float64],
) -> None:
    """
    Linear interpolation from a grid to some of the rows of an image.

    The pixels next to a grid point that is nan will also be nan.

    Parameters
    ----------
    start, stop : int
        The rows of the image to fill, from start up to stop.
    vals : 2d-array
        The values on the grid.
    rows, cols : 1d-array
        The coordinates of the grid, from zero up to the shape of the image.
    image : 2d-array
        The results are written to this array.
    """
    for r in range(start, stop):
        i = np.searchsorted(rows, r, side="right") - 1
        y = (r - rows[i]) / (rows[i + 1] - rows[i])
        for j in range(len(cols) - 1):
            for c in range(cols[j], cols[j + 1]):
                x = (c - cols[j]) / (cols[j + 1] - cols[j])
                image[r, c] = (
                    vals[i, j] * (1 - y) * (1 - x)
                    + vals[i, j + 1] * (1 - y) * x
                    + vals[i + 1, j] * y * (1 - x)
                    + vals[i + 1, j + 1] * y * x
                )


def load_plane(
    filename: str, shape: tuple[int, int], cube_index: int | None
) -> NDArray[np.float64]:
    """
    Load a 2d image from a file that may be a cube.

    Parameters
    ----------
    filename : str
        Fits file to open.
    shape : (int, int)
        The shape of the image.
    cube_index : int
        The number of the plane, if the file has more than one. See
        :func:`AegeanTools.fits_tools.plane_index` for how they are counted.

    Returns
    -------
    data : 2d-array
        The image, as float64.
    """
    # astropy can't memmap files that have to be scaled (BSCALE/BZERO/BLANK). Using
    # a section means that only the plane we need is read from a cube
    with fits.open(filename, memmap=False) as hdus:
        header = hdus[0].header
        naxis = header["NAXIS"]
        if naxis > 4:
            logger.error(f"Too many NAXIS for me {naxis}")
            logger.error("fix your file to be more sane")
            raise Exception("Too many NAXIS")
        rows, cols = slice(0, shape[0]), slice(0, shape[1])
        data = hdus[0].section[
            (*fits_tools.plane_index(header, cube_index), rows, cols)
        ]
        # force float64 for consistency
        return np.array(data, dtype=np.float64)


def filter_plane(
    data: NDArray[np.float64],
    step_size: tuple[int, int],
    box_size: tuple[int, int],
    cores: int,
    domask: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Calculate the background and noise images of an image that is in memory.
    The calculation is done via a box-car approach, at the points of a grid, and
    interpolated to all the pixels. The work is shared between threads, which is
    possible because the functions that do most of it are compiled by numba and
    release the GIL.

    Parameters
    ----------
    data : 2d-array
        The image, as float64. It is changed: the background is subtracted
        from it.

    step_size : (int, int)
        Step size for the filter.

    box_size : (int, int)
        Box size for the filter.

    cores : int
        Number of threads to use.

    domask : bool
        True(Default) = copy data mask to output.

    Returns
    -------
    bkg, rms : numpy.ndarray
        The interpolated background and noise images.
    """
    shape = data.shape
    rows = np.array([*range(0, shape[0], step_size[0]), shape[0]])
    cols = np.array([*range(0, shape[1], step_size[1]), shape[1]])
    box_size = (int(box_size[0]), int(box_size[1]))

    def run(func: Callable[..., None], size: int, *args: Any) -> None:
        """Call func for all of range(size), in small parts that share the threads"""
        edges = np.linspace(0, size, min(size, 16 * cores) + 1).astype(int)
        parts = pool.map(
            lambda start, stop: func(start, stop, *args), edges[:-1], edges[1:]
        )
        # wait for all the parts, this also raises any errors
        list(parts)

    def measure(stat: int) -> NDArray[np.float64]:
        """Make a map of the mean (stat=0) or std (stat=1)"""
        vals = np.empty((len(rows), len(cols)))
        run(clip_points, vals.size, data, rows, cols, box_size, stat, vals)
        image = np.empty(shape)
        run(interpolate_rows, shape[0], vals, rows, cols, image)
        return image

    try:
        with ThreadPoolExecutor(cores) as pool:
            bkg = measure(0)
            logger.debug("background subtraction")
            data -= bkg
            rms = measure(1)
    except KeyboardInterrupt:
        logger.error("Caught keyboard interrupt")
        sys.exit(1)

    if domask:
        mask = ~np.isfinite(data)
        bkg[mask] = np.nan
        rms[mask] = np.nan

    return bkg.astype(np.float32), rms.astype(np.float32)


def filter_grid(
    filename: str,
    step_size: tuple[int, int],
    box_size: tuple[int, int],
    cores: int | None,
    shape: tuple[int, int],
    domask: bool = True,
    cube_index: int | None = 0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Calculate the background and noise images corresponding to the input file.
    See :func:`AegeanTools.BANE.filter_plane`, which does the work once the
    image has been read.

    Parameters
    ----------
    filename : str
        Filename to be filtered.

    step_size : (int, int)
        Step size for the filter.

    box_size : (int, int)
        Box size for the filter.

    cores : int
        Number of cores to use. If None then use all available.

    shape : (int, int)
        The shape of the image in the given file.

    domask : bool
        True(Default) = copy data mask to output.

    cube_index : int
        For 3d data use this index into the third dimension. Default = 0

    Returns
    -------
    bkg, rms : numpy.ndarray
        The interpolated background and noise images.
    """
    if cores is None:
        cores = multiprocessing.cpu_count()
    logger.info(f"using {cores} cores")

    data = load_plane(filename, shape, cube_index)
    return filter_plane(data, step_size, box_size, cores, domask)


def filter_image(
    im_name: str,
    out_base: str | None,
    step_size: tuple[int, int] | None = None,
    box_size: tuple[int, int] | None = None,
    twopass: bool = False,  # Deprecated
    cores: int | None = None,
    mask: bool = True,
    compressed: bool = False,
    cube_index: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
    """
    Create a background and noise image from an input image. Resulting images
    are written to `outbase_bkg.fits` and `outbase_rms.fits`

    Parameters
    ----------
    im_name : str
        Image to filter.

    out_base : str or None
        The output filename base. Will be modified to make _bkg and _rms files.
        If None, then no files are written.

    step_size : (int,int)
        Tuple of the x,y step size in pixels

    box_size : (int,int)
        The size of the box in pixels

    twopass : bool
        Perform a second pass calculation to ensure that the noise is not
        contaminated by the background. Default = False. DEPRECATED

    cores : int
        Number of CPU corse to use. Default = all available

    mask : bool
        Mask the output array to contain np.nna wherever the input array is nan
        or not finite. Default = true

    compressed : bool
        Return a compressed version of the background/noise images. Default =
        False

    cube_index : int
        If the input data is 3d, then use this index for the 3rd dimension.
        Default = None, use the first index.

    Returns
    -------
    bkg, rms : `numpy.ndarray`
        The computed background and rms maps (not compressed)
    """
    # Use the first slice of the 3rd dimension if not specified
    if cube_index is None:
        cube_index = 0

    header = fits.getheader(im_name)
    shape = (header["NAXIS2"], header["NAXIS1"])
    planes = math.prod(fits_tools.plane_shape(header))
    # an image of two axes has no plane to choose, so the index is ignored
    if header["NAXIS"] > 2 and cube_index >= planes:
        logger.error(f"The image has {planes} planes but index {cube_index} was passed")
        return None

    step_size, box_size = _grid_and_box(header, step_size, box_size)

    if compressed:
        if not step_size[0] == step_size[1]:
            step_size = (min(step_size), min(step_size))
            logger.info(
                f"Changing grid to be {step_size} so we can compress the output"
            )

    logger.info(f"using grid_size {step_size}, box_size {box_size}")
    logger.info(f"on data shape {shape}")
    bkg, rms = filter_grid(
        im_name,
        step_size=step_size,
        box_size=box_size,
        cores=cores,
        shape=shape,
        domask=mask,
        cube_index=cube_index,
    )
    logger.info("done")

    if out_base is not None:
        # add a comment to the fits header
        header["HISTORY"] = f"BANE {__version__}"

        bkg_out = "_".join([os.path.expanduser(out_base), "bkg.fits"])
        rms_out = "_".join([os.path.expanduser(out_base), "rms.fits"])

        # Undo the scaling in the header, as it is applied again when reading the file
        bscale, bzero = header.get("BSCALE", 1.0), header.get("BZERO", 0.0)

        # compress
        if compressed:
            hdu = fits.PrimaryHDU((bkg - bzero) / bscale)
            hdu.header = copy.deepcopy(header)
            hdulist = fits.HDUList([hdu])
            compress(hdulist, step_size[0], bkg_out)
            hdulist[0].header = copy.deepcopy(header)
            hdulist[0].data = (rms - bzero) / bscale
            compress(hdulist, step_size[0], rms_out)
        else:
            write_fits((bkg - bzero) / bscale, header, bkg_out)
            write_fits((rms - bzero) / bscale, header, rms_out)

    return bkg, rms


def filter_cube(
    im_name: str,
    out_base: str,
    step_size: tuple[int, int] | None = None,
    box_size: tuple[int, int] | None = None,
    cores: int | None = None,
    mask: bool = True,
) -> tuple[str, str]:
    """
    Create background and noise images for every plane of an input image.
    Each plane is measured as :func:`AegeanTools.BANE.filter_image` measures
    it, with the same grid and box for them all. The results are written to
    `outbase_bkg.fits` and `outbase_rms.fits`, which have the shape of the
    input, so those of a cube are cubes.

    One plane is in memory at a time. The files are written under other names
    and are given their own when they are complete, so a run that fails leaves
    no files that are only partly written.

    Parameters
    ----------
    im_name : str
        Image to filter.

    out_base : str
        The output filename base. Will be modified to make _bkg and _rms files.

    step_size : (int,int)
        Tuple of the x,y step size in pixels

    box_size : (int,int)
        The size of the box in pixels

    cores : int
        Number of CPU cores to use. Default = all available

    mask : bool
        Mask the output to contain np.nan wherever the input is nan or not
        finite. Default = true

    Returns
    -------
    bkg_out, rms_out : str
        The names of the files that were written.
    """
    header = fits.getheader(im_name)
    shape = (header["NAXIS2"], header["NAXIS1"])
    planes = math.prod(fits_tools.plane_shape(header))
    step_size, box_size = _grid_and_box(header, step_size, box_size)
    if cores is None:
        cores = multiprocessing.cpu_count()

    logger.info(f"using grid_size {step_size}, box_size {box_size}")
    logger.info(f"on {planes} planes of shape {shape}")
    logger.info(f"using {cores} cores")

    out_header = _cube_header(header)
    names = [f"{os.path.expanduser(out_base)}_{kind}.fits" for kind in ("bkg", "rms")]
    partial = [name + ".part" for name in names]
    streams: list[fits.StreamingHDU] = []
    try:
        for name in partial:
            # a stream is added to a file that exists, so there must be none
            if os.path.exists(name):
                os.remove(name)
            streams.append(fits.StreamingHDU(name, out_header))

        for plane in range(planes):
            data = load_plane(im_name, shape, plane)
            maps = filter_plane(data, step_size, box_size, cores, mask)
            for stream, image in zip(streams, maps):
                stream.write(image)
            # or this plane would still be in memory while the next is read
            del data, maps, image
            # report up to 20 times
            if (plane + 1) * 20 // planes > plane * 20 // planes:
                logger.info(f"plane {plane + 1} of {planes}")

        for stream in streams:
            stream.close()
        for name, final in zip(partial, names):
            os.replace(name, final)
            logger.info(f"Wrote {final}")
    finally:
        for stream in streams:
            stream.close()
        for name in partial:
            if os.path.exists(name):
                os.remove(name)

    return names[0], names[1]


###
# Helper functions
###
def _grid_and_box(
    header: fits.Header,
    step_size: tuple[int, int] | None,
    box_size: tuple[int, int] | None,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """
    The grid and the box to measure an image with, where they are not given.

    Parameters
    ----------
    header : :class:`astropy.io.fits.Header`
        The header of the image.

    step_size, box_size : (int, int) or None
        Those that were asked for.

    Returns
    -------
    step_size, box_size : (int, int)
        Those to use.
    """
    if step_size is None:
        step_size = get_step_size(header)
    if box_size is None:
        # default to 6x the step size so we have ~ 30beams
        box_size = (step_size[0] * 6, step_size[1] * 6)
    return step_size, box_size


def _cube_header(header: fits.Header) -> fits.Header:
    """
    The header for maps that have the shape of the image they are made from,
    and hold 32 bit floats that are not scaled.

    Parameters
    ----------
    header : :class:`astropy.io.fits.Header`
        The header of the image.

    Returns
    -------
    header : :class:`astropy.io.fits.Header`
        A header for its maps.
    """
    out = header.copy()
    out["BITPIX"] = -32
    # the values are written as they are, and a float is blank when it is nan
    for scaling in ("BSCALE", "BZERO", "BLANK"):
        out.remove(scaling, ignore_missing=True)
    # these are sums over the image, which the maps would not add up to
    for checksum in ("CHECKSUM", "DATASUM"):
        out.remove(checksum, ignore_missing=True)
    out["HISTORY"] = f"BANE {__version__}"
    return out


def get_step_size(header: fits.Header) -> tuple[int, int]:
    """
    Determine the grid spacing for BANE operation.

    This is set to being 4x the synthesized beam width.
    If the beam is not circular then the "width" is sqrt(a*b)

    For the standard 4 pix/beam, the step size will be 16 pixels.

    Parameters
    ----------
    header

    Returns
    -------
    step_size : (int, int)
        The grid spacing for BANE operation
    """
    if "BMAJ" in header and "BMIN" in header:
        beam_size = np.sqrt(abs(header["BMAJ"] * header["BMIN"]))
        if "CDELT1" in header:
            pix_scale = np.sqrt(abs(header["CDELT1"] * header["CDELT2"]))
        elif "CD1_1" in header:
            pix_scale = np.sqrt(abs(header["CD1_1"] * header["CD2_2"]))
            if "CD1_2" in header and "CD2_1" in header:
                if header["CD1_2"] != 0 or header["CD2_1"] != 0:
                    logger.warning(
                        "CD1_2 and/or CD2_1 are non-zero and "
                        + "I don't know what to do with them"
                    )
                    logger.warning("Ingoring them")
        else:
            logger.warning("Cannot determine pixel scale, assuming 4 pixels per beam")
            pix_scale = beam_size / 4.0
        # default to 4x the synthesized beam width
        step_size = int(np.ceil(4 * beam_size / pix_scale))
    else:
        logger.info("BMAJ and/or BMIN not in fits header.")
        logger.info("Assuming 4 pix/beam, so we have step_size = 16 pixels")
        step_size = 16
    return (step_size, step_size)


def write_fits(data: NDArray[Any], header: fits.Header, file_name: str) -> None:
    """
    Combine data and a fits header to write a fits file.

    Parameters
    ----------
    data : numpy.ndarray
        The data to be written.

    header : astropy.io.fits.hduheader
        The header for the fits file.

    file_name : string
        The file to write

    Returns
    -------
    None
    """
    hdu = fits.PrimaryHDU(data)
    hdu.header = header
    hdulist = fits.HDUList([hdu])
    hdulist.writeto(file_name, overwrite=True)
    logger.info(f"Wrote {file_name}")
    return
