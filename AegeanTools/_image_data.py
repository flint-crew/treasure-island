"""
The image that sources are found in, with the maps that go with it.

An :class:`ImageData` holds the image, its background and noise maps, its
header and its WCS. It is made by :func:`load_image_data`, so that there is
no image without its maps, and the functions that find and fit sources take
it as an argument.

This module is private while these functions are new: their signatures can
still change.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter, minimum_filter

from . import __version__, fits_tools
from .BANE import filter_image, get_step_size
from .exceptions import AegeanError
from .fits_tools import load_image_band, write_fits
from .logging import logger, logging
from .models import SimpleSource
from .regions import Region
from .wcs_helpers import Beam, WCSHelper

# The axes after the first two, which the files that are written do not have
EXTRA_AXES = [
    "CRPIX3",
    "CRPIX4",
    "CDELT3",
    "CDELT4",
    "CRVAL3",
    "CRVAL4",
    "CTYPE3",
    "CTYPE4",
]


@dataclass(frozen=True, eq=False)
class ImageData:
    """
    An image and what is needed to find sources in it.

    An image keeps its arrays and its header, but what they hold can change:
    the pixels of the image are blanked where islands are found if that is
    asked for, and writing the maps blanks them where the image is and changes
    the header.

    Attributes
    ----------
    img : 2d-array
        The image, with its background subtracted. Its pixels are blanked
        where islands are found, if that is asked for.

    bkgimg, rmsimg : 2d-array
        The maps of the background and of the noise.

    header : :class:`astropy.io.fits.Header`
        The header of the image.

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`
        The WCS of the image, with its beam and its psf.

    dtype : type
        The type of the pixels of the image when it was read.

    region : :class:`AegeanTools.regions.Region` or None
        Sources are only found in this region.

    dcurve : 2d-array or None
        The curvature of the image as -1, 0 or +1, if it was asked for.

    cube_index : int or None
        For an image cube, the slice that is used.
    """

    img: NDArray[Any]
    bkgimg: NDArray[Any]
    rmsimg: NDArray[Any]
    header: fits.Header
    wcshelper: WCSHelper
    dtype: type
    region: Region | None = None
    dcurve: NDArray[np.int8] | None = None
    cube_index: int | None = None

    @property
    def beam(self) -> Beam:
        """The synthesized beam of the image"""
        return self.wcshelper.beam


def load_region(mask: str | Region | None) -> Region | None:
    """
    The region that a mask stands for.

    Parameters
    ----------
    mask : str or :class:`AegeanTools.regions.Region` or None
        A region, or the name of a file that MIMAS wrote.

    Returns
    -------
    region : :class:`AegeanTools.regions.Region` or None
        None if there is no mask, or no file of that name.
    """
    if mask is None or isinstance(mask, Region):
        return mask
    if os.path.exists(mask):
        logger.info(f"Loading mask from {mask}")
        return Region.load(mask)
    logger.error(f"File {mask} not found for loading")
    return None


def curvature_signs(img: NDArray[Any]) -> NDArray[np.int8]:
    """
    The curvature of an image as -1 at its local maxima, +1 at its local
    minima and 0 elsewhere.
    """
    dcurve = np.zeros(img.shape, dtype=np.int8)
    peaks = maximum_filter(img, size=3)
    troughs = minimum_filter(img, size=3)
    dcurve[np.where(img == peaks)] = -1
    dcurve[np.where(img == troughs)] = 1
    return dcurve


def plane_of_map(
    image_header: fits.Header | None, map_header: fits.Header, cube_index: int | None
) -> int | None:
    """
    Which plane of a background or noise map goes with the plane of the image
    that is being used.

    Parameters
    ----------
    image_header : :class:`astropy.io.fits.Header` or None
        The header of the image, if one has been loaded.

    map_header : :class:`astropy.io.fits.Header`
        The header of the map.

    cube_index : int or None
        The plane of the image that is being used.

    Returns
    -------
    plane : int or None
        The first plane of a map that has only one, which is a map of the plane
        that is being used. The plane of the image, for a map that has as many
        planes as the image.

    Raises
    ------
    AegeanError
        If the map has some other number of planes, as there is then no saying
        which of them is meant.
    """
    planes = math.prod(fits_tools.plane_shape(map_header))
    if planes == 1:
        return 0
    wanted = 1
    if image_header is not None:
        wanted = math.prod(fits_tools.plane_shape(image_header))
    if planes != wanted:
        raise AegeanError(
            f"A map of {planes} planes was given for an image of {wanted}. "
            "Give a map of one plane, or of as many as the image has"
        )
    return cube_index


def load_aux_image(
    image: NDArray[Any],
    auxfile: str,
    image_header: fits.Header | None = None,
    cube_index: int | None = None,
) -> NDArray[Any]:
    """
    Load a fits file (bkg/rms/curve) and make sure that it is the same shape
    as the main image.

    A file with as many planes as the main image has, such as the cubes that
    BANE makes from a cube, is read at the plane of the main image that is
    being used.

    Parameters
    ----------
    image : :class:`numpy.ndarray`
        The main image that has already been loaded.

    auxfile : str
        The auxiliary file to be loaded.

    image_header : :class:`astropy.io.fits.Header` or None
        The header of the main image, which says how many planes it has.

    cube_index : int or None
        The plane of the main image that is being used.

    Returns
    -------
    aux : :class:`numpy.ndarray`
        The loaded image.
    """
    plane = plane_of_map(image_header, fits.getheader(auxfile), cube_index)
    auximg, _ = load_image_band(auxfile, cube_index=plane)

    if auximg.shape != image.shape:
        logger.error(f"file {auxfile} is not the same size as the image map")
        logger.error(f"{auxfile}= {auximg.shape}, image = {image.shape}")
        raise AegeanError(f"file {auxfile} is not the same size as the image map")
    return auximg


def make_bkg_rms(
    filename: str,
    header: fits.Header,
    shape: tuple[int, ...],
    dtype: type,
    forced_rms: float | None = None,
    forced_bkg: float | None = None,
    cores: int | None = None,
    cube_index: int | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """
    Calculate a bkg image and an rms image.

    Parameters
    ----------
    filename : str
        Path of the image file.

    header : :class:`astropy.io.fits.Header`
        The header of the image, for the size of its beam.

    shape : (int, int)
        The shape of the image.

    dtype : type
        The type of a constant map.

    forced_rms : float
        The rms of the image.
        If None:  calculate the rms level (default).
        Otherwise assume a constant rms.

    forced_bkg : float
        The background level of the image.
        If None: calculate the background level (default).
        Otherwise assume a constant background.

    cores : int
        Number of cores to use if different from what is autodetected.

    cube_index : int
        For an image cube, the slice that is used.

    Returns
    -------
    bkg, rms : 2d-array
        The maps of the background and of the noise.
    """
    bkgimg: NDArray[Any] = np.zeros(shape, dtype=dtype)
    rmsimg: NDArray[Any] = np.zeros(shape, dtype=dtype)
    if forced_rms is not None:
        logger.info(f"Forcing rms = {forced_rms}")
        rmsimg[:] = forced_rms
    if forced_bkg is not None:
        logger.info(f"Forcing bkg = {forced_bkg}")
        bkgimg[:] = forced_bkg

    # If we known both the rms and the bkg then there is nothing to compute
    if (forced_rms is not None) and (forced_bkg is not None):
        return bkgimg, rmsimg

    # use the BANE background/rms calculation
    step_size = get_step_size(header)
    box_size = (5 * step_size[0], 5 * step_size[1])

    maps = filter_image(
        im_name=filename,
        out_base=None,
        step_size=step_size,
        box_size=box_size,
        cores=cores,
        cube_index=cube_index,
    )
    if maps is None:
        # filter_image has logged the reason
        raise AegeanError(f"Cannot calculate the background and rms of {filename}")
    bkg, rms = maps
    if forced_rms is None:
        rmsimg = rms
    if forced_bkg is None:
        bkgimg = bkg
    return bkgimg, rmsimg


def load_image_data(
    filename: str,
    hdu_index: int = 0,
    bkgin: str | None = None,
    rmsin: str | None = None,
    beam: Beam | None = None,
    verb: bool = False,
    rms: float | None = None,
    bkg: float | None = None,
    cores: int | None = 1,
    do_curve: bool = False,
    mask: str | Region | None = None,
    psf: str | None = None,
    cube_index: int | None = None,
) -> ImageData:
    """
    Load an image, and load or calculate its background and noise maps.

    Parameters
    ----------
    filename : str
        Main image which source finding is run on

    hdu_index : int
        HDU index of the image within the fits file, default is 0 (first)

    bkgin, rmsin : str
        background and noise image filename

    beam : :class:`AegeanTools.wcs_helpers.Beam`
        Beam object representing the synthsized beam.
        Will replace what is in the FITS header.

    verb : bool
        Verbose. Write extra lines to INFO level log.

    rms, bkg : float
        A float that represents a constant rms/bkg levels for the image.
        Default = None, which causes the rms/bkg to be loaded or calculated.

    cores : int
        Number of cores to use if different from what is autodetected.

    do_curve : bool
        If True a curvature map will be created, default=False.

    mask : str or :class:`AegeanTools.regions.Region`
        filename or Region object

    psf : str
        Filename of a psf image

    cube_index : int
        For an image cube, which slice to use.

    Returns
    -------
    image : :class:`ImageData`
        The image, with its background subtracted, and its maps.
    """
    img, header = load_image_band(filename, hdu_index=hdu_index, cube_index=cube_index)

    debug = logger.isEnabledFor(logging.DEBUG)

    region = load_region(mask)
    wcshelper = WCSHelper.from_header(header, beam, psf_file=psf)
    dtype = type(img[0][0])

    dcurve = None
    if do_curve:
        logger.info("Calculating curvature")
        dcurve = curvature_signs(img)

    bkgimg: NDArray[Any] = np.zeros(img.shape, dtype=dtype)
    rmsimg: NDArray[Any] = np.zeros(img.shape, dtype=dtype)
    # if either of rms or bkg images are not supplied
    # then calculate them both
    if not (rmsin and bkgin):
        if verb:
            logger.info("Calculating background and rms data")
        bkgimg, rmsimg = make_bkg_rms(
            filename=filename,
            header=header,
            shape=img.shape,
            dtype=dtype,
            forced_rms=rms,
            forced_bkg=bkg,
            cores=cores,
            cube_index=cube_index,
        )

    # replace the calculated images with input versions,
    # if the user has supplied them.
    if bkgin:
        if verb:
            logger.info(f"Loading background data from file {bkgin}")
        bkgimg = load_aux_image(img, bkgin, header, cube_index)
    if rmsin:
        if verb:
            logger.info(f"Loading rms data from file {rmsin}")
        rmsimg = load_aux_image(img, rmsin, header, cube_index)

    # subtract the background image from the data image and save
    if verb and debug:
        logger.debug(f"Data max is {np.nanmax(img)}")
        logger.debug("Doing background subtraction")
    img -= bkgimg
    if verb and debug:
        logger.debug(f"Data max is {np.nanmax(img)}")

    # check if the WCS is galactic
    if "lon" in header["CTYPE1"].lower():
        logger.info("Galactic coordinates detected and noted")
        SimpleSource.galactic = True

    return ImageData(
        img=img,
        bkgimg=bkgimg,
        rmsimg=rmsimg,
        header=header,
        wcshelper=wcshelper,
        dtype=dtype,
        region=region,
        dcurve=dcurve,
        cube_index=cube_index,
    )


def output_header(header: fits.Header) -> fits.Header:
    """
    Make the header of an image into that of a file that Aegean writes: it
    says so, and has only two axes. The header is changed and returned.
    """
    header["ORIGIN"] = f"Aegean {__version__}"
    for c in EXTRA_AXES:
        if c in header:
            del header[c]
    return header


def write_background_files(image: ImageData, outbase: str) -> None:
    """
    Write the background, noise, curvature and signal to noise maps of an
    image, as `outbase` with _bkg.fits, _rms.fits, _crv.fits and _snr.fits.

    Parameters
    ----------
    image : :class:`ImageData`
        The image, which has to have its curvature. Its maps are blanked
        where the image is.

    outbase : str
        Basename for output files.
    """
    if image.dcurve is None:
        raise AegeanError("The image was loaded without its curvature")
    img = image.img
    bkgimg, rmsimg = image.bkgimg, image.rmsimg
    curve = np.array(image.dcurve, dtype=bkgimg.dtype)
    # mask these arrays have the same mask the same as the data
    mask = np.where(np.isnan(img))
    bkgimg[mask] = np.nan
    rmsimg[mask] = np.nan
    curve[mask] = np.nan

    # The new files have the header of the image, and so the same WCS
    # projection and other header fields.
    header = output_header(image.header)

    for data, suffix in [
        (bkgimg, "_bkg.fits"),
        (rmsimg, "_rms.fits"),
        (curve, "_crv.fits"),
        (img / rmsimg, "_snr.fits"),
    ]:
        write_fits(data, header, outbase + suffix)
        logger.info(f"Wrote {outbase + suffix}")


def write_image(image: ImageData, outname: str) -> None:
    """
    Save the image data.
    This is probably only useful if the image data has been blanked.

    Parameters
    ----------
    image : :class:`ImageData`
        The image.

    outname : str
        Name for the output file.
    """
    write_fits(image.img, output_header(image.header), outname)
    logger.info(f"Wrote {outname}")
