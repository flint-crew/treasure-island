#! /usr/bin/env python
"""
The Aegean source finding program.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os

import lmfit
import numpy as np
from astropy.io import fits
from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter
from tqdm import tqdm

from . import __version__, _island_fit, cluster, fits_tools, flags
from ._island_fit import CC2FHWM as CC2FHWM
from ._island_fit import FWHM2CC as FWHM2CC
from .angle_tools import bear as bear
from .angle_tools import dec2dms as dec2dms
from .angle_tools import dec2hms as dec2hms
from .angle_tools import gcd as gcd
from .BANE import filter_image, get_step_size
from .catalogs import load_table, table_to_source_list
from .exceptions import AegeanError, AegeanNaNModelError
from .fits_tools import load_image_band, write_fits
from .fitting import Bmatrix as Bmatrix
from .fitting import Cmatrix as Cmatrix
from .fitting import bias_correct as bias_correct
from .fitting import covar_errors as covar_errors
from .fitting import do_lmfit as do_lmfit
from .fitting import elliptical_gaussian as elliptical_gaussian
from .fitting import errors as errors
from .fitting import ntwodgaussian_lmfit
from .logging import logger, logging
from .models import (
    ComponentSource,
    DummyLM,
    IslandFittingData,
    PixelIsland,
    SimpleSource,
    island_itergen,
)
from .models import IslandSource as IslandSource
from .msq2 import MarchingSquares as MarchingSquares
from .regions import Region
from .wcs_helpers import Beam, WCSHelper

# The imports that are written "name as name" are not used in this module since
# the fit of an island moved to _island_fit. They could be imported from here
# before, and other programs may do so. The functions of _island_fit are used
# through the module, so that they do not become names of this one.

__author__ = "Paul Hancock"

header = """#Aegean version {0}
# on dataset: {1}"""


def find_islands(
    im, bkg, rms, seed_clip=5.0, flood_clip=4.0, region=None, wcs=None, log=logger
):
    """
    This function designed to be run as a stand alone process

    Parameters
    ----------
    im, bkg, rms : :class:`numpy.ndarray`
      Image, background, and rms maps

    seed_clip, flood_clip : float
      The seed clip which is used to create islands, and flood clip which is
      used to grow islands. The units are in SNR.

    region : :class:`AegeanTools.regions.Region` or None
      Region over which to find islands. Islands must have at least 1 pixel
      overlap with the region in order to be returned.
      Default = None, no constraints. Region *requires* a wcs to be defined.

    wcs : :class:`AegeanTools.wcs_helpers.WCSHelper` or None
      If a region is specified then this WCSHelper will be used to map sky->pix
      coordinates. Default = None.

    log : `logging.Logger` or None
      Deprecated

    Returns
    -------
    islands : [:class:`AegeanTools.models.PixelIsland`, ...]
      a list of islands
    """
    if (region is not None) and (wcs is None):
        logger.warning(
            "Find islands: Region was passed, but no wcs is defined."
            + " Ignoring region."
        )
        region = None

    # compute SNR image
    snr = abs(im - bkg) / rms

    # mask of pixles that are above the flood_clip
    a = snr >= flood_clip

    if not np.any(a):
        logger.debug("There are no pixels above the clipping limit")
        return []

    # segmentation via scipy
    # structure includes diagonal pixels as single island
    l, n = label(a, structure=np.ones((3, 3)))
    f = find_objects(l)

    logger.debug(f"{im.shape} Found {n} islands total above flood limit")

    islands = []
    for i in range(n):
        xmin, xmax = f[i][0].start, f[i][0].stop
        ymin, ymax = f[i][1].start, f[i][1].stop
        # obey seed clip constraint
        if np.any(snr[xmin:xmax, ymin:ymax] > seed_clip):
            # obey region constraint
            if region is not None:
                y, x = np.where(snr[xmin:xmax, ymin:ymax] >= flood_clip)
                yx = list(zip(y + ymin, x + xmin))
                ra, dec = wcs.wcs.wcs_pix2world(yx, 1).transpose()
                mask = region.sky_within(ra, dec, degin=True)
                if not np.any(mask):
                    continue

            # copy so that we don't blank the master data
            data_box = copy.deepcopy(im[xmin:xmax, ymin:ymax])

            # make mask and blank out pixels with below the noise level or
            # are pixels that are of another island in the FoV
            island_mask = (snr[xmin:xmax, ymin:ymax] < flood_clip) | (
                l[xmin:xmax, ymin:ymax] != i + 1
            )
            data_box[island_mask] = np.nan

            # check if there are any pixels left unmasked
            if not np.any(np.isfinite(data_box)):
                # logger.info("{1} Island {0} has no non-masked pixels"
                #               .format(i,data.shape))
                continue

            island = PixelIsland()
            island.calc_bounding_box(
                np.array(np.nan_to_num(data_box), dtype=bool), offsets=[xmin, ymin]
            )
            island.set_mask(island_mask)
            islands.append(island)

    return islands


class SourceFinder:
    """
    The Aegean source finding algorithm

    Attributes
    ----------
    img, rmsimg, bkgimg : :class:`numpy.ndarray`
        The image, noise, and background maps.

    cube_index : int
          For an image cube, which slice is being used.

    dcurve : :class:`numpy.ndarray`
        Image of +1,0,-1 representing the curvature of `img`.

    header: :class:`astropy.io.fits.header.Header`

    wcshelper : :class:`AegeanTools.wcs_helpers.WCSHelper`

    beam : :class:`AegeanTools.wcs_helpers.Beam`
          Beam object representing the synthesized beam.

    dtype : {float, float32, float64}
        The (original) data type for `img`. Will be enforced upon writing.

    region : :class:`AegeanTools.regions.Region`
        The region that will be used to limit the source finding of Aegean.

    blank : bool
        If true, then the input image will be blanked at the location of each
        of the measured islands.

    docov : bool
        If True, then fitting will be done using the covariance matrix.

    dobais: bool
        Not yet implemented. Default = False

    sources : [ComponentSource|IslandSource|SimpleSource]
      List of sources that have been found/measured.
    """

    def __init__(self, **kwargs):
        # self.global_data = GlobalFittingData()
        self.img = None
        self.dcurve = None
        self.rmsimg = None
        self.bkgimg = None
        self.header = None
        self.beam = None
        self.dtype = None
        self.region = None
        self.wcshelper = None
        self.blank = False
        self.docov = True
        self.dobias = False
        self.cube_index = 0

        self.sources = []

        # # allow the passing of parameters while being lazy programmer
        # for k in kwargs:
        #     if hasattr(self, k):
        #         setattr(self, k, kwargs[k])
        #     else:
        #         print("{0} supplied but ignored".format(k))
        return

    def _gen_flood_wrap(self, data, rmsimg, innerclip, outerclip=None, domask=False):
        """
        Generator function.
        Segment an image into islands and return one island at a time.

        Needs to work for entire image, and also for components
        within an island.

        Parameters
        ----------
        data : 2d-array
          Image array.

        rmsimg : 2d-array
          Noise image.

        innerclip, outerclip :float
          Seed (inner) and flood (outer) clipping values.

        domask : bool
          If True then look for a region mask in globals,
          only return islands that are within the region.
          Default = False.

        Yields
        ------
        data_box : 2d-array
          A island of sources with subthreshold values masked.

        xmin, xmax, ymin, ymax : int
          The corners of the data_box within the initial data array.
        """

        if outerclip is None:
            outerclip = innerclip
        for data_box, xmin, xmax, ymin, ymax in _island_fit.flood(
            data, rmsimg, innerclip, outerclip
        ):
            if domask and (self.region is not None):
                snr = abs(data[xmin:xmax, ymin:ymax]) / rmsimg[xmin:xmax, ymin:ymax]
                y, x = np.where(snr >= outerclip)
                # convert indices of this sub region to indices in
                # the greater image
                yx = list(zip(y + ymin, x + xmin))
                ra, dec = self.wcshelper.wcs.wcs_pix2world(yx, 1).transpose()
                mask = self.region.sky_within(ra, dec, degin=True)
                # if there are no un-masked pixels within the region
                # then we skip this island.
                if not np.any(mask):
                    continue
                logger.debug(f"Mask {mask}")
            yield data_box, xmin, xmax, ymin, ymax

    ##
    # Estimating parameters, converting params -> sources,
    # and sources -> params
    ##
    def estimate_lmfit_parinfo(
        self,
        data,
        rmsimg,
        curve,
        innerclip,
        outerclip=None,
        offsets=(0, 0),
        max_summits=None,
    ):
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

        Returns
        -------
        model : :class:`lmfit.Parameters`
          The initial estimate of parameters for the components
          within this island.
        """
        return _island_fit.initial_parameters(
            data=data,
            rmsimg=rmsimg,
            curve=curve,
            innerclip=innerclip,
            outerclip=outerclip,
            origin=offsets,
            max_summits=max_summits,
            wcshelper=self.wcshelper,
        )

    def result_to_components(self, result, model, island_data, isflags):
        """
        Convert fitting results into a set of components

        Parameters
        ----------
        result : lmfit.MinimizerResult
          The fitting results.

        model : lmfit.Parameters
          The model that was fit.

        island_data : :class:`AegeanTools.models.IslandFittingData`
          Data about the island that was fit.

        isflags : int
          Flags that should be added to this island
          in addition to those within the model)

        Returns
        -------
        sources : list
          A list of components, and islands if requested.
        """
        xmin, xmax, ymin, ymax = island_data.offsets
        box = slice(int(xmin), int(xmax)), slice(int(ymin), int(ymax))
        rms = self.rmsimg[box]
        bkg = self.bkgimg[box]

        sources = _island_fit.to_components(
            result=result,
            model=model,
            isle_num=island_data.isle_num,
            xmin=xmin,
            ymin=ymin,
            is_flag=isflags,
            bkg=bkg,
            rms=rms,
            wcshelper=self.wcshelper,
        )

        if self.blank:
            outerclip = island_data.scalars[1]
            _island_fit.blank_island(
                image=self.img,
                idata=island_data.i,
                rms=rms,
                outerclip=outerclip,
                xmin=xmin,
                ymin=ymin,
            )

        # calculate the integrated island flux if required
        if island_data.doislandflux:
            _, outerclip, _ = island_data.scalars
            sources.append(
                _island_fit.to_island_source(
                    idata=island_data.i,
                    isle_num=island_data.isle_num,
                    # an island without components is said to have one
                    components=max(len(sources), 1),
                    box=island_data.offsets,
                    outerclip=outerclip,
                    bkg=bkg,
                    rms=rms,
                    wcshelper=self.wcshelper,
                )
            )
        return sources

    ##
    # Setting up 'global' data and calculating bkg/rms
    ##
    def load_globals(
        self,
        filename,
        hdu_index=0,
        bkgin=None,
        rmsin=None,
        beam=None,
        verb=False,
        rms=None,
        bkg=None,
        cores=1,
        do_curve=False,
        mask=None,
        psf=None,
        blank=False,
        docov=True,
        cube_index=None,
    ):
        """
        Populate the global_data object by loading or calculating
        the various components

        Parameters
        ----------
        filename : str or HDUList
          Main image which source finding is run on

        hdu_index : int
          HDU index of the image within the fits file, default is 0 (first)

        bkgin, rmsin : str or HDUList
          background and noise image filename or HDUList

        beam : :class:`AegeanTools.fits_image.Beam`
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
          If True a curvature map will be created, default=True.

        mask : str or :class:`AegeanTools.regions.Region`
          filename or Region object

        psf : str or HDUList
          Filename or HDUList of a psf image

        blank : bool
          True = blank output image where islands are found.
          Default = False.

        docov : bool
          True = use covariance matrix in fitting.
          Default = True.

        cube_index : int
          For an image cube, which slice to use.

        """
        # don't reload already loaded data
        if self.img is not None:
            return

        img, header = load_image_band(
            filename, hdu_index=hdu_index, cube_index=cube_index
        )

        debug = logger.isEnabledFor(logging.DEBUG)

        if mask is not None:
            # allow users to supply and object instead of a filename
            if isinstance(mask, Region):
                self.region = mask
            elif os.path.exists(mask):
                logger.info(f"Loading mask from {mask}")
                self.region = Region.load(mask)
            else:
                logger.error(f"File {mask} not found for loading")
                self.region = None

        self.wcshelper = WCSHelper.from_header(header, beam, psf_file=psf)
        self.beam = self.wcshelper.beam

        self.img = img
        self.header = header
        self.dtype = type(self.img[0][0])
        self.bkgimg = np.zeros(self.img.shape, dtype=self.dtype)
        self.rmsimg = np.zeros(self.img.shape, dtype=self.dtype)

        self.cube_index = cube_index

        if do_curve:
            logger.info("Calculating curvature")
            # calculate curvature but store it as -1,0,+1
            dcurve = np.zeros(self.img.shape, dtype=np.int8)
            peaks = maximum_filter(self.img, size=3)
            troughs = minimum_filter(self.img, size=3)
            pmask = np.where(self.img == peaks)
            tmask = np.where(self.img == troughs)
            dcurve[pmask] = -1
            dcurve[tmask] = 1
            self.dcurve = dcurve

        # if either of rms or bkg images are not supplied
        # then calculate them both
        if not (rmsin and bkgin):
            if verb:
                logger.info("Calculating background and rms data")
            self._make_bkg_rms(
                filename=filename,
                forced_rms=rms,
                forced_bkg=bkg,
                cores=cores,
            )

        # replace the calculated images with input versions,
        # if the user has supplied them.
        if bkgin:
            if verb:
                logger.info(f"Loading background data from file {bkgin}")
            self.bkgimg = self._load_aux_image(img, bkgin)
        if rmsin:
            if verb:
                logger.info(f"Loading rms data from file {rmsin}")
            self.rmsimg = self._load_aux_image(img, rmsin)

        # subtract the background image from the data image and save
        if verb and debug:
            logger.debug(f"Data max is {np.nanmax(img)}")
            logger.debug("Doing background subtraction")
        img -= self.bkgimg
        self.img = img
        if verb and debug:
            logger.debug(f"Data max is {np.nanmax(img)}")

        self.blank = blank
        self.docov = docov

        # Default to false until I can verify that this is working
        self.dobias = False

        # check if the WCS is galactic
        if "lon" in self.header["CTYPE1"].lower():
            logger.info("Galactic coordinates detected and noted")
            SimpleSource.galactic = True
        return

    def save_background_files(
        self,
        image_filename,
        hdu_index=0,
        bkgin=None,
        rmsin=None,
        beam=None,
        rms=None,
        bkg=None,
        cores=1,
        outbase=None,
        cube_index=None,
    ):
        """
        Generate and save the background and RMS maps as FITS files.
        They are saved in the current directly as aegean-background.fits
        and aegean-rms.fits.

        Parameters
        ----------
        image_filename : str or HDUList
          Input image.

        hdu_index : int
          If fits file has more than one hdu, it can be specified here.
          Default = 0.

        bkgin, rmsin : str or HDUList
          Background and noise image filename or HDUList

        beam : :class:`AegeanTools.fits_image.Beam`
          Beam object representing the synthsized beam.
          Will replace what is in the FITS header.

        rms, bkg : float
          A float that represents a constant rms/bkg level for the image.
          Default = None, which causes the rms/bkg to be loaded or calculated.

        cores : int
          Number of cores to use if different from what is autodetected.

        outbase : str
          Basename for output files.

        cube_index : int
          If images are 3d, use this index into the 3rd axis.
        """

        logger.info("Saving background / RMS maps")
        # load image, and load/create background/rms images
        self.load_globals(
            image_filename,
            hdu_index=hdu_index,
            bkgin=bkgin,
            rmsin=rmsin,
            beam=beam,
            verb=True,
            rms=rms,
            bkg=bkg,
            cores=cores,
            do_curve=True,
            cube_index=cube_index,
        )
        img = self.img
        bkgimg, rmsimg = self.bkgimg, self.rmsimg
        curve = np.array(self.dcurve, dtype=bkgimg.dtype)
        # mask these arrays have the same mask the same as the data
        mask = np.where(np.isnan(img))
        bkgimg[mask] = np.nan
        rmsimg[mask] = np.nan
        curve[mask] = np.nan

        # Generate the new FITS files by copying the existing HDU
        # and assigning new data. This gives the new files the same
        # WCS projection and other header fields.
        header = self.header
        # Set the ORIGIN to indicate Aegean made this file
        header["ORIGIN"] = f"Aegean {__version__}"
        for c in [
            "CRPIX3",
            "CRPIX4",
            "CDELT3",
            "CDELT4",
            "CRVAL3",
            "CRVAL4",
            "CTYPE3",
            "CTYPE4",
        ]:
            if c in header:
                del header[c]

        if outbase is None:
            outbase, _ = os.path.splitext(os.path.basename(image_filename))
        noise_out = outbase + "_rms.fits"
        background_out = outbase + "_bkg.fits"
        curve_out = outbase + "_crv.fits"
        snr_out = outbase + "_snr.fits"

        write_fits(bkgimg, header, background_out)
        logger.info(f"Wrote {background_out}")

        write_fits(rmsimg, header, noise_out)
        logger.info(f"Wrote {noise_out}")

        write_fits(curve, header, curve_out)
        logger.info(f"Wrote {curve_out}")

        write_fits(img / rmsimg, header, snr_out)
        logger.info(f"Wrote {snr_out}")
        return

    def save_image(self, outname):
        """
        Save the image data.
        This is probably only useful if the image data has been blanked.

        Parameters
        ----------
        outname : str
          Name for the output file.
        """
        header = self.header
        header["ORIGIN"] = f"Aegean {__version__}"
        # delete some axes that we aren't going to need
        for c in [
            "CRPIX3",
            "CRPIX4",
            "CDELT3",
            "CDELT4",
            "CRVAL3",
            "CRVAL4",
            "CTYPE3",
            "CTYPE4",
        ]:
            if c in header:
                del header[c]
        write_fits(self.img, header, outname)
        logger.info(f"Wrote {outname}")
        return

    def _make_bkg_rms(self, filename, forced_rms=None, forced_bkg=None, cores=None):
        """
        Calculate an rms image and a bkg image.

        Parameters
        ----------
        filename : str
          Path of the image file.

        forced_rms : float
          The rms of the image.
          If None:  calculate the rms level (default).
          Otherwise assume a constant rms.

        forced_bkg : float
          The background level of the image.
          If None: calculate the background level (default).
          Otherwise assume a constant background.

        cores: int
          Number of cores to use if different from what is autodetected.

        """
        if forced_rms is not None:
            logger.info(f"Forcing rms = {forced_rms}")
            self.rmsimg[:] = forced_rms
        if forced_bkg is not None:
            logger.info(f"Forcing bkg = {forced_bkg}")
            self.bkgimg[:] = forced_bkg

        # If we known both the rms and the bkg then there is nothing to compute
        if (forced_rms is not None) and (forced_bkg is not None):
            return

        # use the BANE background/rms calculation
        step_size = get_step_size(self.header)
        box_size = (5 * step_size[0], 5 * step_size[1])

        bkg, rms = filter_image(
            im_name=filename,
            out_base=None,
            step_size=step_size,
            box_size=box_size,
            cores=cores,
            cube_index=self.cube_index,
        )
        if forced_rms is None:
            self.rmsimg = rms
        if forced_bkg is None:
            self.bkgimg = bkg

        return

    def _load_aux_image(self, image, auxfile):
        """
        Load a fits file (bkg/rms/curve) and make sure that
        it is the same shape as the main image.

        A file with as many planes as the main image has, such as the cubes
        that BANE makes from a cube, is read at the plane of the main image
        that is being used.

        Parameters
        ----------
        image : :class:`numpy.ndarray`
          The main image that has already been loaded.

        auxfile : str
          The auxiliary file to be loaded.

        Returns
        -------
        aux : :class:`numpy.ndarray`
          The loaded image.
        """
        plane = _plane_of_map(self.header, fits.getheader(auxfile), self.cube_index)
        auximg, _ = load_image_band(auxfile, cube_index=plane)

        if auximg.shape != image.shape:
            logger.error(f"file {auxfile} is not the same size as the image map")
            logger.error(f"{auxfile}= {auximg.shape}, image = {image.shape}")
            raise AegeanError(f"file {auxfile} is not the same size as the image map")
            # sys.exit(1)
        return auximg

    ##
    # Fitting and refitting
    ##
    def _refit_islands(self, group, stage, outerclip=None, istart=0):
        """
        Do island refitting (priorized fitting) on a group of islands.

        Parameters
        ----------
        group : list
          A list of components grouped by island.

        stage : int
          Refitting stage.

        outerclip : float
          Ignored, placed holder for future development.

        istart : int
          The starting island number.

        Returns
        -------
        sources : list
          List of sources (and islands).
        """
        sources = []

        data = self.img
        rmsimg = self.rmsimg

        for inum, isle in enumerate(group, start=istart):
            logger.debug("-=-")
            logger.debug(f"input island = {isle[0].island}, {len(isle)} components")

            # set up the parameters for each of the sources within the island
            i = 0
            params = lmfit.Parameters()
            shape = data.shape
            xmin, ymin = shape
            xmax = ymax = 0

            # island_mask = []
            src_valid_psf = None
            # keep track of the sources that are actually being refit
            # this may be a subset of all sources in the island
            included_sources = []
            for src in isle:
                pixbeam = Beam(*self.wcshelper.get_psf_sky2pix(src.ra, src.dec))
                # find the right pixels from the ra/dec
                source_x, source_y = self.wcshelper.sky2pix([src.ra, src.dec])
                source_x -= 1
                source_y -= 1
                x = int(round(source_x))
                y = int(round(source_y))

                logger.debug(f"pixel location ({source_x:5.2f},{source_y:5.2f})")
                # reject sources that are outside the image bounds,
                # or which have nan data/rms values
                if (
                    not 0 <= x < shape[0]
                    or not 0 <= y < shape[1]
                    or not np.isfinite(data[x, y])
                    or not np.isfinite(rmsimg[x, y])
                    or pixbeam is None
                ):
                    logger.debug(
                        f"Source ({src.island},{src.source}) not within usable region: skipping"
                    )
                    continue
                else:
                    # Keep track of the last source to have a valid psf
                    # so that we can use it later on
                    src_valid_psf = src
                # determine the shape parameters in pixel values
                _, _, sx, sy, theta = self.wcshelper.sky2pix_ellipse(
                    [src.ra, src.dec], src.a / 3600, src.b / 3600, src.pa
                )
                sx *= FWHM2CC
                sy *= FWHM2CC

                logger.debug(
                    f"Source shape [sky coords]  {src.a:5.2f}x{src.b:5.2f}@{src.pa:05.2f}"
                )
                logger.debug(
                    f"Source shape [pixel coords] {sx:4.2f}x{sy:4.2f}@{theta:05.2f}"
                )

                # choose a region that is 2x the major axis of the source,
                # 4x semimajor axis a
                width = 4 * sx
                ywidth = int(round(width)) + 1
                xwidth = int(round(width)) + 1

                # adjust the size of the island to include this source. The
                # box is of whole pixels, as the positions of the model are
                # counted from its first pixel: a division that leaves half a
                # pixel puts every source half a pixel from where it is
                xmin = min(xmin, max(0, x - xwidth // 2))
                ymin = min(ymin, max(0, y - ywidth // 2))
                xmax = max(xmax, min(shape[0], x + xwidth // 2 + 1))
                ymax = max(ymax, min(shape[1], y + ywidth // 2 + 1))

                s_lims = [0.8 * min(sx, pixbeam.b * FWHM2CC), max(sy, sx) * 1.25]

                # Set up the parameters for the fit, including constraints
                prefix = f"c{i}_"
                params.add(prefix + "amp", value=src.peak_flux, vary=True)
                # for now the xo/yo are locations within the main image,
                # we correct this later
                params.add(
                    prefix + "xo",
                    value=source_x,
                    min=source_x - sx / 2.0,
                    max=source_x + sx / 2.0,
                    vary=stage >= 2,
                )
                params.add(
                    prefix + "yo",
                    value=source_y,
                    min=source_y - sy / 2.0,
                    max=source_y + sy / 2.0,
                    vary=stage >= 2,
                )
                params.add(
                    prefix + "sx",
                    value=sx,
                    min=s_lims[0],
                    max=s_lims[1],
                    vary=stage >= 3,
                )
                params.add(
                    prefix + "sy",
                    value=sy,
                    min=s_lims[0],
                    max=s_lims[1],
                    vary=stage >= 3,
                )
                params.add(prefix + "theta", value=theta, vary=stage >= 3)
                params.add(prefix + "flags", value=0, vary=False)
                # this source is being refit so add it to the list
                included_sources.append(src)
                i += 1

                # TODO: Allow this mask to be used in conjunction with
                # the FWHM mask that is defined further on

            if i == 0:
                logger.debug(f"No sources found in island {src.island}")
                continue
            params.add("components", value=i, vary=False)
            # params.components = i
            logger.debug(f" {i} components being fit")
            # now we correct the xo/yo positions to be
            # relative to the sub-image
            logger.debug(f"xmxxymyx {xmin} {xmax} {ymin} {ymax}")
            for i in range(int(params["components"].value)):
                prefix = f"c{i}_"
                # must update limits before the value as limits are
                # enforced when the value is updated
                params[prefix + "xo"].min -= xmin
                params[prefix + "xo"].max -= xmin
                params[prefix + "xo"].value -= xmin
                params[prefix + "yo"].min -= ymin
                params[prefix + "yo"].max -= ymin
                params[prefix + "yo"].value -= ymin
            # logger.debug(params)
            # don't fit if there are no sources
            if params["components"].value < 1:
                logger.info(f"Island {src.island} has no components")
                continue

            # this .copy() will stop us from modifying the parent region when
            # we later apply our mask.
            idata = data[int(xmin) : int(xmax), int(ymin) : int(ymax)].copy()
            # now convert these back to indices within the idata region
            # island_mask = np.array([(x-xmin, y-ymin) for x,y in island_mask])

            allx, ally = np.indices(idata.shape)
            # mask to include pixels that are withn the FWHM
            # of the sources being fit
            mask_params = copy.deepcopy(params)
            for i in range(int(mask_params["components"].value)):
                prefix = f"c{i}_"
                mask_params[prefix + "amp"].value = 1
            mask_model = ntwodgaussian_lmfit(mask_params)
            mask = np.where(mask_model(allx.ravel(), ally.ravel()) <= 0.1)
            mask = allx.ravel()[mask], ally.ravel()[mask]
            del mask_params

            idata[mask] = np.nan

            mx, my = np.where(np.isfinite(idata))
            non_nan_pix = len(mx)
            total_pix = len(allx.ravel())
            logger.debug("island extracted:")
            logger.debug(f" x[{xmin}:{xmax}] y[{ymin}:{ymax}]")
            logger.debug(f" max = {np.nanmax(idata)}")
            logger.debug(
                f" total {total_pix}, masked {total_pix - non_nan_pix}, not masked {non_nan_pix}"
            )

            # Check to see that each component has some data within
            # the central 3x3 pixels of it's location
            # If not then we don't fit that component
            for i in range(int(params["components"].value)):
                prefix = f"c{i}_"
                # figure out a box around the center of this
                cx, cy = (
                    params[prefix + "xo"].value,
                    params[prefix + "yo"].value,
                )  # central pixel coords
                logger.debug(f" comp {i}")
                logger.debug(f"  x0, y0 {cx} {cy}")
                xmx = int(round(np.clip(cx + 2, 0, idata.shape[0])))
                xmn = int(round(np.clip(cx - 1, 0, idata.shape[0])))
                ymx = int(round(np.clip(cy + 2, 0, idata.shape[1])))
                ymn = int(round(np.clip(cy - 1, 0, idata.shape[1])))
                square = idata[xmn:xmx, ymn:ymx]
                # if there are no not-nan pixels in this region
                # then don't vary any parameters
                if not np.any(np.isfinite(square)):
                    logger.debug(f" not fitting component {i}")
                    params[prefix + "amp"].value = np.nan
                    for p in ["amp", "xo", "yo", "sx", "sy", "theta"]:
                        params[prefix + p].vary = False
                        params[prefix + p].stderr = np.nan
                        # the above results in an error of -1 later on
                    params[prefix + "flags"].value |= flags.NOTFIT

            # determine the number of free parameters and
            # if we have enough data for a fit
            nfree = np.count_nonzero([params[p].vary for p in params.keys()])
            logger.debug(params)
            if nfree < 1:
                logger.debug(" Island has no components to fit")
                result = DummyLM()
                model = params
            else:
                if non_nan_pix < nfree:
                    logger.debug(
                        f"More free parameters {nfree} than available pixels {non_nan_pix}"
                    )
                    if non_nan_pix >= params["components"].value:
                        logger.debug("Fixing all parameters except amplitudes")
                        for p in params.keys():
                            if "amp" not in p:
                                params[p].vary = False
                    else:
                        logger.debug(" no not-masked pixels, skipping")
                    continue

                # do the fit
                # if the pixel beam is not valid, then recalculate using
                # the location of the last source to have a valid psf
                if pixbeam is None:
                    if src_valid_psf is not None:
                        pixbeam = self.wcshelper.get_pixbeam(
                            src_valid_psf.ra, src_valid_psf.dec
                        )
                    else:
                        logger.critical("Cannot determine pixel beam")
                errs = np.nanmax(rmsimg[int(xmin) : int(xmax), int(ymin) : int(ymax)])
                fit = _island_fit.fit_pixels(
                    idata, params, pixbeam=pixbeam, noise=errs, docov=self.docov
                )
                result, model = fit.result, fit.model

            # convert the results to a source object
            offsets = (xmin, xmax, ymin, ymax)
            # TODO allow for island fluxes in the refitting.
            island_data = IslandFittingData(
                inum, i=idata, offsets=offsets, doislandflux=False, scalars=(4, 4, None)
            )
            new_src = self.result_to_components(result, model, island_data, src.flags)

            for ns, s in zip(new_src, included_sources):
                # preserve the uuid so we can do exact
                # matching between catalogs
                ns.uuid = s.uuid

                # flag the sources as having been priorized
                ns.flags |= flags.PRIORIZED

                # if the position wasn't fit then copy the errors
                # from the input catalog
                if stage < 2:
                    ns.err_ra = s.err_ra
                    ns.err_dec = s.err_dec
                    ns.flags |= flags.FIXED2PSF

                # if the shape wasn't fit then copy the errors
                # from the input catalog
                if stage < 3:
                    ns.err_a = s.err_a
                    ns.err_b = s.err_b
                    ns.err_pa = s.err_pa
            sources.extend(new_src)
        return sources

    def _fit_island(self, island_data):
        """
        Take an Island, do all the parameter estimation and fitting.


        Parameters
        ----------
        island_data : :class:`AegeanTools.models.IslandFittingData`
          The island to be fit.

        Returns
        -------
        sources : list
          The sources that were fit.
        """

        island = _island_fit.make_island(
            island_data, self.img, self.bkgimg, self.rmsimg, self.wcshelper
        )
        if island is None:
            return []

        innerclip, outerclip, max_summits = island_data.scalars
        options = _island_fit.FitOptions(
            innerclip=innerclip,
            outerclip=outerclip,
            max_summits=max_summits,
            docov=self.docov,
            dobias=self.dobias,
            doislandflux=island_data.doislandflux,
        )

        # The initial guess and the conversion to sources are methods, which a
        # subclass can replace, so they are the ones that are used
        def guess(island, options, wcshelper):
            return self.estimate_lmfit_parinfo(
                island.data,
                island.rms,
                island.curvature,
                options.innerclip,
                options.outerclip,
                offsets=[island.xmin, island.ymin],
                max_summits=options.max_summits,
            )

        def convert(island, result, model, is_flag, options, wcshelper):
            # this blanks the island in the image too, if that was asked for
            return self.result_to_components(result, model, island_data, is_flag)

        return _island_fit.fit_island(
            island, options, self.wcshelper, guess=guess, convert=convert
        )

    def find_sources_in_image(
        self,
        filename,
        hdu_index=0,
        outfile=None,
        rms=None,
        bkg=None,
        max_summits=None,
        innerclip=5,
        outerclip=4,
        cores=None,
        rmsin=None,
        bkgin=None,
        beam=None,
        doislandflux=False,
        nopositive=False,
        nonegative=False,
        mask=None,
        imgpsf=None,
        blank=False,
        docov=True,
        cube_index=None,
        progress=True,
        executor=None,
    ):
        """
        Run the Aegean source finder.


        Parameters
        ----------
        filename : str or HDUList
          Image filename or HDUList.

        hdu_index : int
          The index of the FITS HDU (extension).

        outfile : str
          file for printing catalog
          (NOT a table, just a text file of my own design)

        rms : float
          Use this rms for the entire image
          (will also assume that background is 0)

        max_summits : int
          Fit up to this many components to each island
          (extras are included but not fit)

        innerclip, outerclip : float
          The seed (inner) and flood (outer) clipping level (sigmas).

        cores : int
          Number of CPU cores to use. None means all cores.

        rmsin, bkgin : str or HDUList
          Filename or HDUList for the noise and background images.
          If either are None, then it will be calculated internally.

        beam : (major, minor, pa)
          Floats representing the synthesised beam (degrees).
          Replaces whatever is given in the FITS header.
          If the FITS header has no BMAJ/BMIN then this is required.

        doislandflux : bool
          If True then each island will also be characterized.

        nopositive, nonegative : bool
          Whether to return positive or negative sources.
          Default nopositive=False, nonegative=True.

        mask : str
          The filename of a region file created by MIMAS.
          Islands outside of this region will be ignored.

        imgpsf : str or HDUList
           Filename or HDUList for a psf image.

        blank : bool
          Cause the output image to be blanked where islands are found.

        docov : bool
          If True then include covariance matrix in the fitting process.
          Default=True

        cube_index : int
          For image cubes, cube_index determines which slice is used.

        progress : bool, Default=True
            Show a progress bar when fitting island groups

        executor : :class:`concurrent.futures.Executor`
            What fits the islands, in batches. A pool of 4 to 8 processes
            takes a third to a fifth of the time for more than about 500
            islands, and threads are of no use. On a worker of dask, which
            cannot start processes, give the executor of dask. No executor is
            made here: without one, the islands are fitted in this process,
            one after the other. The sources are the same ones, and their
            measurements can differ in the last digits. The islands are fitted
            here as well if a subclass overrides estimate_lmfit_parinfo or
            result_to_components, which cannot be given to an executor.

        Returns
        -------
        sources : list
          List of sources found.
        """

        # Tell numpy to be quiet
        np.seterr(invalid="ignore")
        if cores is not None:
            if not (cores >= 1):
                raise AssertionError("cores must be one or more")
        else:
            cores = multiprocessing.cpu_count()

        self.load_globals(
            filename,
            hdu_index=hdu_index,
            bkgin=bkgin,
            rmsin=rmsin,
            beam=beam,
            verb=True,
            rms=rms,
            bkg=bkg,
            cores=cores,
            mask=mask,
            psf=imgpsf,
            blank=blank,
            docov=docov,
            cube_index=cube_index,
        )

        logger.info(
            f"beam = {self.beam.a * 3600:5.2f}'' x {self.beam.b * 3600:5.2f}'' at {self.beam.pa:5.2f}deg"
        )
        # stop people from doing silly things.
        if outerclip > innerclip:
            outerclip = innerclip
        logger.info(f"seedclip={innerclip}")
        logger.info(f"floodclip={outerclip}")

        islands = find_islands(
            im=self.img,
            bkg=np.zeros_like(self.img),
            rms=self.rmsimg,
            seed_clip=innerclip,
            flood_clip=outerclip,
            region=self.region,
            wcs=self.wcshelper,
        )
        logger.info(f"Found {len(islands)} islands")
        logger.info("Begin fitting")

        island_group = []
        isle_num = 0

        for island in islands:
            [[xmin, xmax], [ymin, ymax]] = island.bounding_box

            i = copy.deepcopy(self.img[xmin:xmax, ymin:ymax])
            i[island.mask] = np.nan

            # ignore empty islands
            # This should now be impossible to trigger
            if not np.any(np.isfinite(i)):
                logger.warning("Empty island detected, this should be imposisble.")
                continue
            isle_num += 1
            scalars = (innerclip, outerclip, max_summits)
            offsets = (xmin, xmax, ymin, ymax)
            island_data = IslandFittingData(isle_num, i, scalars, offsets, doislandflux)
            island_group.append(island_data)

        # An executor fits with the functions of _island_fit. A subclass can
        # replace the two methods that are the steps of the fit, and those
        # cannot be given to another process
        if executor is not None and (
            type(self).estimate_lmfit_parinfo is not SourceFinder.estimate_lmfit_parinfo
            or type(self).result_to_components is not SourceFinder.result_to_components
        ):
            logger.warning(
                "estimate_lmfit_parinfo or result_to_components is overridden, "
                "so the islands are fitted here and not by the executor"
            )
            executor = None

        # now fit all the islands
        fitted = []
        with tqdm(
            total=isle_num, desc="Fitting Islands:", disable=not progress
        ) as pbar:
            if executor is None:
                for i in island_group:
                    try:
                        # update bar as each individual island is fit
                        pbar.update(1)
                        fitted.append(self._fit_island(i))
                    except AegeanNaNModelError:
                        continue
            else:
                made = [
                    _island_fit.make_island(
                        i, self.img, self.bkgimg, self.rmsimg, self.wcshelper
                    )
                    for i in island_group
                ]
                # an island without a beam is not fitted
                with_beam = [island for island in made if island is not None]
                pbar.update(len(made) - len(with_beam))
                options = _island_fit.FitOptions(
                    innerclip=innerclip,
                    outerclip=outerclip,
                    max_summits=max_summits,
                    docov=self.docov,
                    dobias=self.dobias,
                    doislandflux=doislandflux,
                )
                fitted = _island_fit.fit_islands(
                    with_beam,
                    options,
                    self.wcshelper,
                    executor=executor,
                    progress=pbar.update,
                )
                # The islands are blanked once they are all fitted. The fit of
                # an island does not depend on the others being blanked: only
                # the pixels next to its own matter, and those are of no other
                # island. An island without components is not blanked
                if self.blank:
                    for island, srcs in zip(with_beam, fitted):
                        if srcs:
                            _island_fit.blank_island(
                                image=self.img,
                                idata=island.data,
                                rms=island.rms,
                                outerclip=outerclip,
                                xmin=island.xmin,
                                ymin=island.ymin,
                            )

        sources = []
        for srcs in fitted:
            for src in srcs:
                # ignore sources that we have been told to ignore
                if (src.peak_flux > 0 and nopositive) or (
                    src.peak_flux < 0 and nonegative
                ):
                    continue
                sources.append(src)

        # Write the output to the output file
        if outfile:
            print(
                header.format(__version__, filename),
                file=outfile,
            )
            print(ComponentSource.header, file=outfile)
            for s in sources:
                print(str(s), file=outfile)

        self.sources.extend(sources)
        logger.info(f"Fit {len(sources)} sources")
        return sources

    def priorized_fit_islands(
        self,
        filename,
        catalogue,
        hdu_index=0,
        outfile=None,
        bkgin=None,
        rmsin=None,
        cores=1,
        rms=None,
        bkg=None,
        beam=None,
        imgpsf=None,
        catpsf=None,
        stage=3,
        ratio=None,
        outerclip=3,
        doregroup=True,
        regroup_eps=None,
        docov=True,
        cube_index=None,
        progress=True,
    ):
        """
        Take an input catalog, and image, and optional background/noise images
        fit the flux and ra/dec for each of the given sources, keeping the
        morphology fixed

        Multiple cores can be specified, and will be used.

        Parameters
        ----------
        filename : str or HDUList
            Image filename or HDUList.

        catalogue : str or list
            Input catalogue file name or list of ComponentSource objects.

        hdu_index : int
            The index of the FITS HDU (extension).

        outfile : str
            file for printing catalog
            (NOT a table, just a text file of my own design)

        rmsin, bkgin : str or HDUList
            Filename or HDUList for the noise and background images.
            If either are None, then it will be calculated internally.

        cores : int
            Number of CPU cores to use. None means all cores.

        rms : float
            Use this rms for the entire image
            (will also assume that background is 0)

        beam : (float, float, float)
            (major, minor, pa) representing the synthesised beam (degrees).
            Replaces whatever is given in the FITS header.
            If the FITS header has no BMAJ/BMIN then this is required.

        imgpsf : str or HDUList
            Filename or HDUList for a psf image.

        catpsf : str or HDUList
            Filename or HDUList for the catalogue psf image.

        stage : int
            Refitting stage

        ratio : float
            If not None - ratio of image psf to catalog psf,
            otherwise interpret from catalogue or image if possible

        outerclip : float
            The flood (outer) clipping level (sigmas).

        doregroup : bool, Default=True
            Relabel all the islands/groups to ensure that nearby
            components are jointly fit.

        regroup_eps: float, Default=None
            The linking parameter for regouping. Components that are
            closer than this distance (in arcmin) will be jointly fit.
            If NONE, then use 4x the average source major axis size (after
            rescaling if required).

        docov : bool, Default=True
            If True then include covariance matrix in the fitting process.

        cube_index : int, Default=None
            For image cubes, slice determines which slice is used.

        progress : bool, Default=True
            Show a progress bar when fitting island groups

        Returns
        -------
        sources : list
            List of sources measured.

        """

        from AegeanTools.cluster import regroup_dbscan

        self.load_globals(
            filename,
            hdu_index=hdu_index,
            bkgin=bkgin,
            rmsin=rmsin,
            beam=beam,
            verb=True,
            rms=rms,
            bkg=bkg,
            cores=cores,
            do_curve=False,
            psf=imgpsf,
            docov=docov,
            cube_index=cube_index,
        )

        # load the table and convert to an input source list
        if isinstance(catalogue, str):
            input_table = load_table(catalogue)
            input_sources = np.array(table_to_source_list(input_table))
        else:
            input_sources = np.array(catalogue)

        if len(input_sources) < 1:
            logger.debug("No input sources for priorized fitting")
            return []

        # reject sources with missing params
        ok = True
        for param in ["ra", "dec", "peak_flux", "a", "b", "pa"]:
            if np.isnan(getattr(input_sources[0], param)):
                logger.info(f"Source 0, is missing param '{param}'")
                ok = False
        if not ok:
            logger.error("Missing parameters! Not fitting.")
            logger.error("Maybe your table is missing or mis-labeled columns?")
            return []
        del ok

        # Do the resizing
        logger.info(f"{len(input_sources)} sources in catalog")
        sources = cluster.resize(input_sources, ratio=ratio, wcshelper=self.wcshelper)
        logger.info(f"{len(sources)} sources accepted")

        if len(sources) < 1:
            logger.debug("No sources accepted for priorized fitting")
            return []

        # compute eps if it's not defined
        if regroup_eps is None:
            # s.a is in arcsec but we assume regroup_eps is in arcmin
            regroup_eps = 4 * np.mean([s.a / 60 for s in sources])
        # convert regroup_eps into a value appropriate for a cartesian measure
        regroup_eps = np.sin(np.radians(regroup_eps / 60))
        input_sources = sources
        # redo the grouping if required
        if doregroup:
            # TODO: scale eps in some appropriate manner
            groups = regroup_dbscan(input_sources, eps=regroup_eps)
        else:
            groups = list(island_itergen(input_sources))

        logger.info("Begin fitting")

        island_groups = []  # will be a list of groups of islands
        island_group = []  # will be a list of islands
        group_size = 20

        for island in groups:
            island_group.append(island)
            # If the island group is full queue it for the subprocesses to fit
            if len(island_group) >= group_size:
                island_groups.append(island_group)
                island_group = []
        # The last partially-filled island group also needs to
        #  be queued for fitting
        if len(island_group) > 0:
            island_groups.append(island_group)

        sources = []
        with tqdm(
            total=len(island_groups),
            desc="Refitting Island Groups",
            disable=not progress,
        ) as pbar:
            for i, g in enumerate(island_groups):
                # the numbers of the islands go on from one group to the next
                srcs = self._refit_islands(g, stage, outerclip, istart=i * group_size)
                # update bar as each individual island is fit
                pbar.update(1)
                sources.extend(srcs)

        sources = sorted(sources)

        # Write the output to the output file
        if outfile:
            print(
                header.format(__version__, filename),
                file=outfile,
            )
            print(ComponentSource.header, file=outfile)
            for source in sources:
                print(str(source), file=outfile)

        logger.info(f"fit {len(sources)} components")
        self.sources.extend(sources)
        return sources


# Helpers
def fix_shape(source):
    """
    Ensure that a>=b for a given source object.
    If a<b then swap a/b and increment pa by 90.
    err_a/err_b are also swapped as needed.

    Parameters
    ----------
    source : object
      any object with a/b/pa/err_a/err_b properties

    """
    _island_fit.fix_shape(source)


def pa_limit(pa):
    """
    Position angle is periodic with period 180 deg
    Constrain pa such that -90<pa<=90

    Parameters
    ----------
    pa : float
      Initial position angle.

    Returns
    -------
    pa : float
      Rotate position angle.
    """
    return _island_fit.pa_limit(pa)


def theta_limit(theta):
    """
    Angle theta is periodic with period pi.
    Constrain theta such that -pi/2<theta<=pi/2.

    Parameters
    ----------
    theta : float
      Input angle.

    Returns
    -------
    theta : float
      Rotate angle.
    """
    while theta <= -1 * np.pi / 2:
        theta += np.pi
    while theta > np.pi / 2:
        theta -= np.pi
    return theta


def _plane_of_map(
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


def get_aux_files(basename):
    """
    Look for and return all the aux files that are associated with
    this filename. Will look for:
    - background (_bkg.fits)
    - rms        (_rms.fits)
    - mask       (.mim)
    - catalogue  (_comp.fits)
    - psf map    (_psf.fits)

    will return filenames if they exist, or None where they do not.

    Parameters
    ----------
    basename : str
      The name/path of the input image.

    Returns
    -------
    aux : dict
      Dict of filenames or None with keys (bkg, rms, mask, cat, psf)
    """
    base = os.path.splitext(basename)[0]
    files = {
        "bkg": base + "_bkg.fits",
        "rms": base + "_rms.fits",
        "mask": base + ".mim",
        "cat": base + "_comp.fits",
        "psf": base + "_psf.fits",
    }

    for k in files.keys():
        if not os.path.exists(files[k]):
            files[k] = None
    return files
