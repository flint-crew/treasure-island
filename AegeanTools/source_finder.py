#! /usr/bin/env python
"""
The Aegean source finding program.
"""

from __future__ import annotations

import copy
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any, TextIO

import lmfit
import numpy as np
from astropy.io import fits
from numpy.typing import NDArray
from scipy.ndimage import find_objects, label

from . import __version__ as __version__
from . import _finding, _image_data, _island_fit
from . import cluster as cluster
from . import flags as flags
from ._island_fit import CC2FHWM as CC2FHWM
from ._island_fit import FWHM2CC as FWHM2CC
from .angle_tools import bear as bear
from .angle_tools import dec2dms as dec2dms
from .angle_tools import dec2hms as dec2hms
from .angle_tools import gcd as gcd
from .BANE import filter_image as filter_image
from .BANE import get_step_size as get_step_size
from .catalogs import load_table as load_table
from .catalogs import table_to_source_list as table_to_source_list
from .exceptions import AegeanError
from .exceptions import AegeanNaNModelError as AegeanNaNModelError
from .fits_tools import load_image_band as load_image_band
from .fits_tools import write_fits as write_fits
from .fitting import Bmatrix as Bmatrix
from .fitting import Cmatrix as Cmatrix
from .fitting import bias_correct as bias_correct
from .fitting import covar_errors as covar_errors
from .fitting import do_lmfit as do_lmfit
from .fitting import elliptical_gaussian as elliptical_gaussian
from .fitting import errors as errors
from .fitting import ntwodgaussian_lmfit as ntwodgaussian_lmfit
from .logging import logger, logging
from .models import ComponentSource, IslandFittingData, PixelIsland
from .models import DummyLM as DummyLM
from .models import IslandSource as IslandSource
from .models import SimpleSource as SimpleSource
from .models import island_itergen as island_itergen
from .msq2 import MarchingSquares as MarchingSquares
from .regions import Region
from .wcs_helpers import Beam, WCSHelper

# The imports that are written "name as name" are not used in this module since
# the fit of an island moved to _island_fit, and the image and the two ways of
# finding sources to _image_data and _finding. They could be imported from here
# before, and other programs may do so. The functions of those modules are used
# through the module, so that they do not become names of this one.

__author__ = "Paul Hancock"

header = _finding.HEADER


def find_islands(
    im: NDArray[Any],
    bkg: NDArray[Any],
    rms: NDArray[Any],
    seed_clip: float = 5.0,
    flood_clip: float = 4.0,
    region: Region | None = None,
    wcs: WCSHelper | None = None,
    log: logging.Logger | None = logger,
) -> list[PixelIsland]:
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
            if region is not None and wcs is not None:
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

    The image and its maps are an :class:`AegeanTools._image_data.ImageData`,
    and the work is done by the functions of :mod:`AegeanTools._finding`. This
    class keeps the image between calls, and has the steps of the fit that a
    subclass can replace as methods.

    Attributes
    ----------
    image : :class:`AegeanTools._image_data.ImageData` or None
        The image and its maps, once they are loaded. The attributes below
        are those of the image, and are None until then.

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

    initialisers : tuple of str
        The ways to guess the components of an island, as names of
        :data:`AegeanTools._island_fit.INITIALISERS`. Each guess is fitted and
        the best fit is kept. It is "peaks" alone unless others are asked for.

    sources : [ComponentSource|IslandSource|SimpleSource]
      List of sources that have been found/measured.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.image: _image_data.ImageData | None = None
        self.blank = False
        self.docov = True
        self.dobias = False
        self.initialisers: tuple[str, ...] = _island_fit.DEFAULT_INITIALISERS
        self.sources: list[_finding.Source] = []

    def _loaded(self) -> _image_data.ImageData:
        """The image, which has to be loaded"""
        if self.image is None:
            raise AegeanError("No image has been loaded")
        return self.image

    def _replaced(self, name: str) -> bool:
        """
        Whether a step of the fit is not the method that SourceFinder has: a
        subclass has its own, or another was put in its place, on the class
        or on this finder.
        """
        method = getattr(self, name)
        return getattr(method, "__func__", method) is not _STEPS[name]

    # What the image holds, as it could be read from here before
    @property
    def img(self) -> NDArray[Any] | None:
        return None if self.image is None else self.image.img

    @property
    def bkgimg(self) -> NDArray[Any] | None:
        return None if self.image is None else self.image.bkgimg

    @property
    def rmsimg(self) -> NDArray[Any] | None:
        return None if self.image is None else self.image.rmsimg

    @property
    def dcurve(self) -> NDArray[np.int8] | None:
        return None if self.image is None else self.image.dcurve

    @property
    def header(self) -> fits.Header | None:
        return None if self.image is None else self.image.header

    @property
    def wcshelper(self) -> WCSHelper | None:
        return None if self.image is None else self.image.wcshelper

    @property
    def beam(self) -> Beam | None:
        return None if self.image is None else self.image.beam

    @property
    def dtype(self) -> type | None:
        return None if self.image is None else self.image.dtype

    @property
    def region(self) -> Region | None:
        return None if self.image is None else self.image.region

    @property
    def cube_index(self) -> int | None:
        return 0 if self.image is None else self.image.cube_index

    ##
    # Estimating parameters, converting params -> sources,
    # and sources -> params
    ##
    def estimate_lmfit_parinfo(
        self,
        data: NDArray[np.floating[Any]],
        rmsimg: NDArray[np.floating[Any]],
        curve: NDArray[np.int8],
        innerclip: float,
        outerclip: float | None = None,
        offsets: tuple[int, int] = (0, 0),
        max_summits: int | None = None,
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
            wcshelper=self._loaded().wcshelper,
        )

    def result_to_components(
        self,
        result: _finding.FitResult,
        model: lmfit.Parameters,
        island_data: IslandFittingData,
        isflags: int,
    ) -> list[_finding.Source]:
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
        return _finding.components_of_fit(
            self._loaded(), result, model, island_data, isflags, blank=self.blank
        )

    ##
    # Setting up 'global' data and calculating bkg/rms
    ##
    def load_globals(
        self,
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
        blank: bool = False,
        docov: bool = True,
        cube_index: int | None = None,
    ) -> None:
        """
        Populate the global_data object by loading or calculating
        the various components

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
          If True a curvature map will be created, default=True.

        mask : str or :class:`AegeanTools.regions.Region`
          filename or Region object

        psf : str
          Filename of a psf image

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
        if self.image is not None:
            return

        self.image = _image_data.load_image_data(
            filename,
            hdu_index=hdu_index,
            bkgin=bkgin,
            rmsin=rmsin,
            beam=beam,
            verb=verb,
            rms=rms,
            bkg=bkg,
            cores=cores,
            do_curve=do_curve,
            mask=mask,
            psf=psf,
            cube_index=cube_index,
        )
        self.blank = blank
        self.docov = docov

        # Default to false until I can verify that this is working
        self.dobias = False

    def save_background_files(
        self,
        image_filename: str,
        hdu_index: int = 0,
        bkgin: str | None = None,
        rmsin: str | None = None,
        beam: Beam | None = None,
        rms: float | None = None,
        bkg: float | None = None,
        cores: int | None = 1,
        outbase: str | None = None,
        cube_index: int | None = None,
    ) -> None:
        """
        Generate and save the background and RMS maps as FITS files.
        They are saved in the current directly as aegean-background.fits
        and aegean-rms.fits.

        Parameters
        ----------
        image_filename : str
          Input image.

        hdu_index : int
          If fits file has more than one hdu, it can be specified here.
          Default = 0.

        bkgin, rmsin : str
          Background and noise image filename

        beam : :class:`AegeanTools.wcs_helpers.Beam`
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
        if outbase is None:
            outbase, _ = os.path.splitext(os.path.basename(image_filename))
        _image_data.write_background_files(self._loaded(), outbase)

    def save_image(self, outname: str) -> None:
        """
        Save the image data.
        This is probably only useful if the image data has been blanked.

        Parameters
        ----------
        outname : str
          Name for the output file.
        """
        _image_data.write_image(self._loaded(), outname)

    ##
    # Fitting and refitting
    ##
    def _fit_island(self, island_data: IslandFittingData) -> list[_finding.Source]:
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
        # The conversion to sources is a method, which can be replaced, so it
        # is the one that is used. So is the initial guess, if it has been
        # replaced: it is then the only guess of an island. If not, the
        # guesses are those of the initialisers
        replaced = self._replaced("estimate_lmfit_parinfo")
        return _finding.fit_island_data(
            self._loaded(),
            island_data,
            docov=self.docov,
            dobias=self.dobias,
            estimate=self.estimate_lmfit_parinfo if replaced else None,
            to_components=self.result_to_components,
            initialisers=self.initialisers,
        )

    def find_sources_in_image(
        self,
        filename: str,
        hdu_index: int = 0,
        outfile: TextIO | None = None,
        rms: float | None = None,
        bkg: float | None = None,
        max_summits: int | None = None,
        innerclip: float = 5,
        outerclip: float = 4,
        cores: int | None = None,
        rmsin: str | None = None,
        bkgin: str | None = None,
        beam: Beam | None = None,
        doislandflux: bool = False,
        nopositive: bool = False,
        nonegative: bool = False,
        mask: str | Region | None = None,
        imgpsf: str | None = None,
        blank: bool = False,
        docov: bool = True,
        cube_index: int | None = None,
        progress: bool = True,
        executor: Executor | None = None,
        initialisers: Sequence[str] | None = None,
    ) -> list[_finding.Source]:
        """
        Run the Aegean source finder.


        Parameters
        ----------
        filename : str
          Image filename.

        hdu_index : int
          The index of the FITS HDU (extension).

        outfile : file
          an open file for printing catalog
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

        rmsin, bkgin : str
          Filename for the noise and background images.
          If either are None, then it will be calculated internally.

        beam : :class:`AegeanTools.wcs_helpers.Beam`
          The synthesised beam (degrees).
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

        imgpsf : str
           Filename for a psf image.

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
            here as well if estimate_lmfit_parinfo or result_to_components
            is replaced, by a subclass or on the finder, as such a method
            cannot be given to an executor.

        initialisers : list of str
            The ways to guess the components of an island, of "peaks",
            "prominent" and "mixture". If not given it is "peaks" alone: an
            island then has one guess, a component at each of its local
            maxima, which is what Aegean always did. With more than one,
            each gives one or more guesses of the model of an island. Every
            guess is fitted, and the fit that is best for the number of its
            parameters is the one that is kept: see
            :func:`AegeanTools._island_fit.fit_island`. An island that the
            named ones have no guess for gets that of the peaks. They are
            not used if estimate_lmfit_parinfo is replaced, by a subclass or
            on the finder, which is then the only guess.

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

        # a name that is not known is an error before anything is loaded
        self.initialisers = _island_fit.initialiser_names(initialisers)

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
        image = self._loaded()

        logger.info(
            f"beam = {image.beam.a * 3600:5.2f}'' x {image.beam.b * 3600:5.2f}'' at {image.beam.pa:5.2f}deg"
        )
        # stop people from doing silly things.
        if outerclip > innerclip:
            outerclip = innerclip
        logger.info(f"seedclip={innerclip}")
        logger.info(f"floodclip={outerclip}")

        islands = find_islands(
            im=image.img,
            bkg=np.zeros_like(image.img),
            rms=image.rmsimg,
            seed_clip=innerclip,
            flood_clip=outerclip,
            region=image.region,
            wcs=image.wcshelper,
        )
        logger.info(f"Found {len(islands)} islands")
        logger.info("Begin fitting")

        island_group = _finding.cut_islands(
            image,
            islands,
            innerclip=innerclip,
            outerclip=outerclip,
            max_summits=max_summits,
            doislandflux=doislandflux,
        )

        # An executor fits with the functions of _island_fit. The two methods
        # that are the steps of the fit can be replaced, and those cannot be
        # given to another process
        if executor is not None and (
            self._replaced("estimate_lmfit_parinfo")
            or self._replaced("result_to_components")
        ):
            logger.warning(
                "estimate_lmfit_parinfo or result_to_components is overridden, "
                "so the islands are fitted here and not by the executor"
            )
            executor = None

        # now fit all the islands
        fitted = _finding.fit_blind(
            image,
            island_group,
            _island_fit.FitOptions(
                innerclip=innerclip,
                outerclip=outerclip,
                max_summits=max_summits,
                docov=self.docov,
                dobias=self.dobias,
                doislandflux=doislandflux,
                initialisers=self.initialisers,
            ),
            blank=self.blank,
            fit_one=self._fit_island,
            executor=executor,
            progress=progress,
        )
        sources = _finding.keep_signs(
            fitted, nopositive=nopositive, nonegative=nonegative
        )

        # Write the output to the output file
        if outfile:
            _finding.print_catalogue(outfile, filename, sources)

        self.sources.extend(sources)
        logger.info(f"Fit {len(sources)} sources")
        return sources

    def priorized_fit_islands(
        self,
        filename: str,
        catalogue: str | Sequence[ComponentSource],
        hdu_index: int = 0,
        outfile: TextIO | None = None,
        bkgin: str | None = None,
        rmsin: str | None = None,
        cores: int | None = 1,
        rms: float | None = None,
        bkg: float | None = None,
        beam: Beam | None = None,
        imgpsf: str | None = None,
        catpsf: str | None = None,
        stage: int = 3,
        ratio: float | None = None,
        outerclip: float = 3,
        doregroup: bool = True,
        regroup_eps: float | None = None,
        docov: bool = True,
        cube_index: int | None = None,
        progress: bool = True,
    ) -> list[_finding.Source]:
        """
        Take an input catalog, and image, and optional background/noise images
        fit the flux and ra/dec for each of the given sources, keeping the
        morphology fixed

        Multiple cores can be specified, and will be used.

        Parameters
        ----------
        filename : str
            Image filename.

        catalogue : str or list
            Input catalogue file name or list of ComponentSource objects.

        hdu_index : int
            The index of the FITS HDU (extension).

        outfile : file
            an open file for printing catalog
            (NOT a table, just a text file of my own design)

        rmsin, bkgin : str
            Filename for the noise and background images.
            If either are None, then it will be calculated internally.

        cores : int
            Number of CPU cores to use. None means all cores.

        rms : float
            Use this rms for the entire image
            (will also assume that background is 0)

        beam : :class:`AegeanTools.wcs_helpers.Beam`
            The synthesised beam (degrees).
            Replaces whatever is given in the FITS header.
            If the FITS header has no BMAJ/BMIN then this is required.

        imgpsf : str
            Filename for a psf image.

        catpsf : str
            Filename for the catalogue psf image. Not used.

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

        # The fits are converted by result_to_components, which a subclass
        # can replace
        sources = _finding.fit_priorized(
            self._loaded(),
            catalogue,
            stage=stage,
            ratio=ratio,
            doregroup=doregroup,
            regroup_eps=regroup_eps,
            docov=self.docov,
            to_components=self.result_to_components,
            progress=progress,
        )
        if sources is None:
            # there was nothing to fit
            return []

        # Write the output to the output file
        if outfile:
            _finding.print_catalogue(outfile, filename, sources)

        logger.info(f"fit {len(sources)} components")
        self.sources.extend(sources)
        return sources


# Helpers
# The steps of the fit as SourceFinder has them, to tell if one was replaced
_STEPS = {
    "estimate_lmfit_parinfo": SourceFinder.estimate_lmfit_parinfo,
    "result_to_components": SourceFinder.result_to_components,
}


def fix_shape(source: ComponentSource) -> None:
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


def pa_limit(pa: float) -> float:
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


def theta_limit(theta: float) -> float:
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


def get_aux_files(basename: str) -> dict[str, str | None]:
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
    files: dict[str, str | None] = {
        "bkg": base + "_bkg.fits",
        "rms": base + "_rms.fits",
        "mask": base + ".mim",
        "cat": base + "_comp.fits",
        "psf": base + "_psf.fits",
    }

    for k, name in files.items():
        if name is not None and not os.path.exists(name):
            files[k] = None
    return files
