"""
The two ways of finding the sources of an image, as functions of an
:class:`AegeanTools._image_data.ImageData`.

The blind search cuts the image into islands and fits each of them with the
functions of :mod:`AegeanTools._island_fit`. The priorized fit takes the
sources of a catalogue and fits them again in the image.

The functions take the steps that a :class:`AegeanTools.source_finder.SourceFinder`
has as methods as arguments, so that a subclass of it still changes the fit.

This module is private while these functions are new: their signatures can
still change.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, TextIO, TypeAlias, cast

import lmfit
import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from . import __version__, _island_fit, cluster, flags
from ._image_data import ImageData
from ._island_fit import FWHM2CC
from .catalogs import load_table, table_to_source_list
from .exceptions import AegeanError, AegeanNaNModelError
from .fitting import ntwodgaussian_lmfit
from .logging import logger
from .models import (
    ComponentSource,
    DummyLM,
    IslandFittingData,
    IslandSource,
    PixelIsland,
    island_itergen,
)
from .wcs_helpers import Beam

Source = ComponentSource | IslandSource
FitResult: TypeAlias = lmfit.minimizer.MinimizerResult | DummyLM

# The steps of the fit that a SourceFinder has as methods, which a subclass can
# replace. The first is its estimate_lmfit_parinfo, the second its
# result_to_components, and the third its _fit_island
EstimateParinfo = Callable[..., lmfit.Parameters | None]
ResultToComponents = Callable[
    [FitResult, lmfit.Parameters, IslandFittingData, int], list[Source]
]
FitIslandData = Callable[[IslandFittingData], list[Source]]

HEADER = """#Aegean version {0}
# on dataset: {1}"""

# The islands of a catalogue are fitted in groups of this many, which is the
# step of the progress bar and of their numbers
PRIOR_GROUP_SIZE = 20


def clips(island_data: IslandFittingData) -> tuple[float, float, int | None]:
    """The inner clip, the outer clip and the most summits of an island"""
    if island_data.scalars is None:
        raise AegeanError(f"Island {island_data.isle_num} has no clipping levels")
    return island_data.scalars


def print_catalogue(outfile: TextIO, filename: str, sources: Iterable[Source]) -> None:
    """Write sources to a text file, one on each line, under a header"""
    print(HEADER.format(__version__, filename), file=outfile)
    print(ComponentSource.header, file=outfile)
    for source in sources:
        print(str(source), file=outfile)


##
# The blind search
##
def cut_islands(
    image: ImageData,
    islands: Iterable[PixelIsland],
    *,
    innerclip: float,
    outerclip: float,
    max_summits: int | None,
    doislandflux: bool,
) -> list[IslandFittingData]:
    """
    Cut the pixels of each island out of the image, and number the islands
    from 1.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image.

    islands : [:class:`AegeanTools.models.PixelIsland`, ...]
        Where the islands are, from :func:`AegeanTools.source_finder.find_islands`.

    innerclip, outerclip : float
        The seed (inner) and flood (outer) clipping level (sigmas).

    max_summits : int or None
        Fit up to this many components to each island.

    doislandflux : bool
        If True then each island will also be characterized.

    Returns
    -------
    island_group : [:class:`AegeanTools.models.IslandFittingData`, ...]
        The islands to fit.
    """
    island_group = []
    isle_num = 0
    for island in islands:
        [[xmin, xmax], [ymin, ymax]] = island.bounding_box

        pixels = copy.deepcopy(image.img[xmin:xmax, ymin:ymax])
        pixels[island.mask] = np.nan

        # ignore empty islands
        # This should now be impossible to trigger
        if not np.any(np.isfinite(pixels)):
            logger.warning("Empty island detected, this should be imposisble.")
            continue
        isle_num += 1
        island_group.append(
            IslandFittingData(
                isle_num,
                pixels,
                (innerclip, outerclip, max_summits),
                (xmin, xmax, ymin, ymax),
                doislandflux,
            )
        )
    return island_group


def components_of_fit(
    image: ImageData,
    result: FitResult,
    model: lmfit.Parameters,
    island_data: IslandFittingData,
    isflags: int,
    *,
    blank: bool,
) -> list[Source]:
    """
    Convert fitting results into a set of components

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image that the island is in.

    result : lmfit.MinimizerResult
        The fitting results.

    model : lmfit.Parameters
        The model that was fit.

    island_data : :class:`AegeanTools.models.IslandFittingData`
        Data about the island that was fit.

    isflags : int
        Flags that should be added to this island
        in addition to those within the model)

    blank : bool
        Blank the pixels of the island in the image.

    Returns
    -------
    sources : list
        A list of components, and islands if requested.
    """
    xmin, xmax, ymin, ymax = island_data.offsets
    box = slice(int(xmin), int(xmax)), slice(int(ymin), int(ymax))
    rms = image.rmsimg[box]
    bkg = image.bkgimg[box]

    sources: list[Source] = []
    sources += _island_fit.to_components(
        result=result,
        model=model,
        isle_num=island_data.isle_num,
        xmin=xmin,
        ymin=ymin,
        is_flag=isflags,
        bkg=bkg,
        rms=rms,
        wcshelper=image.wcshelper,
    )

    if blank:
        _island_fit.blank_island(
            image=image.img,
            idata=island_data.i,
            rms=rms,
            outerclip=clips(island_data)[1],
            xmin=xmin,
            ymin=ymin,
        )

    # calculate the integrated island flux if required
    if island_data.doislandflux:
        sources.append(
            _island_fit.to_island_source(
                idata=island_data.i,
                isle_num=island_data.isle_num,
                # an island without components is said to have one
                components=max(len(sources), 1),
                box=island_data.offsets,
                outerclip=clips(island_data)[1],
                bkg=bkg,
                rms=rms,
                wcshelper=image.wcshelper,
            )
        )
    return sources


def fit_island_data(
    image: ImageData,
    island_data: IslandFittingData,
    *,
    docov: bool,
    dobias: bool,
    estimate: EstimateParinfo | None,
    to_components: ResultToComponents,
    initialisers: Sequence[str] | None = None,
) -> list[Source]:
    """
    Take an island, do all the parameter estimation and fitting.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image that the island is in.

    island_data : :class:`AegeanTools.models.IslandFittingData`
        The island to be fit.

    docov, dobias : bool
        Fit with the covariance of the noise, and correct the bias.

    estimate, to_components : function
        The initial guess and the conversion to sources, which are methods
        of a SourceFinder. If estimate is None the guesses are those of the
        initialisers.

    initialisers : list of str
        The ways to guess the components of the island, as names of
        :data:`AegeanTools._island_fit.INITIALISERS`. The default ones if
        not given.

    Returns
    -------
    sources : list
        The sources that were fit.
    """
    island = _island_fit.make_island(
        island_data, image.img, image.bkgimg, image.rmsimg, image.wcshelper
    )
    if island is None:
        return []

    innerclip, outerclip, max_summits = clips(island_data)
    options = _island_fit.FitOptions(
        innerclip=innerclip,
        outerclip=outerclip,
        max_summits=max_summits,
        docov=docov,
        dobias=dobias,
        doislandflux=island_data.doislandflux,
        initialisers=_island_fit.initialiser_names(initialisers),
    )

    guess: _island_fit.InitialGuess | None = None
    if estimate is not None:
        method = estimate

        def guess(
            island: _island_fit.Island,
            options: _island_fit.FitOptions,
            wcshelper: Any,
        ) -> lmfit.Parameters | None:
            return method(
                island.data,
                island.rms,
                island.curvature,
                options.innerclip,
                options.outerclip,
                offsets=(island.xmin, island.ymin),
                max_summits=options.max_summits,
            )

    def convert(
        island: _island_fit.Island,
        result: FitResult,
        model: lmfit.Parameters,
        is_flag: int,
        options: _island_fit.FitOptions,
        wcshelper: Any,
    ) -> list[Source]:
        # this blanks the island in the image too, if that was asked for
        return to_components(result, model, island_data, is_flag)

    return _island_fit.fit_island(
        island,
        options,
        image.wcshelper,
        guess=guess,
        convert=convert,
    )


def fit_blind(
    image: ImageData,
    island_group: Sequence[IslandFittingData],
    options: _island_fit.FitOptions,
    *,
    blank: bool,
    fit_one: FitIslandData,
    executor: Executor | None = None,
    progress: bool = True,
) -> list[list[Source]]:
    """
    Fit the islands of a blind search.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image that the islands are in.

    island_group : [:class:`AegeanTools.models.IslandFittingData`, ...]
        The islands, from :func:`cut_islands`.

    options : :class:`AegeanTools._island_fit.FitOptions`
        How the islands are fitted by an executor.

    blank : bool
        Blank the pixels of the islands in the image.

    fit_one : function
        Fits one island, when there is no executor.

    executor : :class:`concurrent.futures.Executor` or None
        Fits the islands in batches. Without one they are fitted here, one
        after the other.

    progress : bool
        Show a progress bar.

    Returns
    -------
    fitted : list of lists
        The sources of each island that was fitted.
    """
    fitted: list[list[Source]] = []
    with tqdm(
        total=len(island_group), desc="Fitting Islands:", disable=not progress
    ) as pbar:
        if executor is None:
            for island_data in island_group:
                try:
                    # update bar as each individual island is fit
                    pbar.update(1)
                    fitted.append(fit_one(island_data))
                except AegeanNaNModelError:
                    continue
            return fitted

        made = [
            _island_fit.make_island(
                island_data, image.img, image.bkgimg, image.rmsimg, image.wcshelper
            )
            for island_data in island_group
        ]
        # an island without a beam is not fitted
        with_beam = [island for island in made if island is not None]
        pbar.update(len(made) - len(with_beam))
        fitted = _island_fit.fit_islands(
            with_beam,
            options,
            image.wcshelper,
            executor=executor,
            progress=pbar.update,
        )
        # The islands are blanked once they are all fitted. The fit of
        # an island does not depend on the others being blanked: only
        # the pixels next to its own matter, and those are of no other
        # island. An island without components is not blanked
        if blank:
            for island, srcs in zip(with_beam, fitted):
                if srcs:
                    _island_fit.blank_island(
                        image=image.img,
                        idata=island.data,
                        rms=island.rms,
                        outerclip=options.outerclip,
                        xmin=island.xmin,
                        ymin=island.ymin,
                    )
    return fitted


def keep_signs(
    fitted: Iterable[Iterable[Source]], *, nopositive: bool, nonegative: bool
) -> list[Source]:
    """The sources of all the islands, without those of a sign that is not wanted"""
    sources = []
    for srcs in fitted:
        for src in srcs:
            # ignore sources that we have been told to ignore
            if (src.peak_flux > 0 and nopositive) or (src.peak_flux < 0 and nonegative):
                continue
            sources.append(src)
    return sources


##
# The priorized fit
##
@dataclass(eq=False)
class PriorIsland:
    """
    The sources of a catalogue that are fitted together, as a model in a box
    of the image.

    Attributes
    ----------
    params : :class:`lmfit.Parameters`
        The model, with the positions counted from the corner of the box.

    sources : [:class:`AegeanTools.models.ComponentSource`, ...]
        The sources of the catalogue that are in the model, in its order.

    xmin, xmax, ymin, ymax : int
        The box of the image that holds the sources.

    pixbeam : :class:`AegeanTools.wcs_helpers.Beam`
        The beam in pixels, for the correlation of the noise.
    """

    params: lmfit.Parameters
    sources: list[ComponentSource]
    xmin: int
    xmax: int
    ymin: int
    ymax: int
    pixbeam: Beam

    @property
    def box(self) -> tuple[slice, slice]:
        return slice(self.xmin, self.xmax), slice(self.ymin, self.ymax)


def prior_island(
    image: ImageData, isle: Sequence[ComponentSource], stage: int
) -> PriorIsland | None:
    """
    The model of the sources of an island of a catalogue, and the box of the
    image that they are fitted in.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image.

    isle : [:class:`AegeanTools.models.ComponentSource`, ...]
        The sources of the island.

    stage : int
        What is fitted: the fluxes (1), the positions too (2), the shapes
        too (3).

    Returns
    -------
    island : :class:`PriorIsland` or None
        None if no source of the island is in a usable part of the image.
    """
    data, rmsimg, wcshelper = image.img, image.rmsimg, image.wcshelper
    shape = data.shape
    xmin, ymin = shape
    xmax = ymax = 0
    params = lmfit.Parameters()
    # the sources that are actually being refit, which may be a subset of all
    # sources in the island
    included: list[ComponentSource] = []
    pixbeam = None

    for src in isle:
        pixbeam = Beam(*wcshelper.get_psf_sky2pix(src.ra, src.dec))
        # find the right pixels from the ra/dec
        source_x, source_y = wcshelper.sky2pix([src.ra, src.dec])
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
        ):
            logger.debug(
                f"Source ({src.island},{src.source}) not within usable region: skipping"
            )
            continue
        # determine the shape parameters in pixel values
        _, _, sx, sy, theta = wcshelper.sky2pix_ellipse(
            [src.ra, src.dec], src.a / 3600, src.b / 3600, src.pa
        )
        sx *= FWHM2CC
        sy *= FWHM2CC

        logger.debug(
            f"Source shape [sky coords]  {src.a:5.2f}x{src.b:5.2f}@{src.pa:05.2f}"
        )
        logger.debug(f"Source shape [pixel coords] {sx:4.2f}x{sy:4.2f}@{theta:05.2f}")

        # choose a region that is 2x the major axis of the source,
        # 4x semimajor axis a
        width = int(round(4 * sx)) + 1

        # adjust the size of the island to include this source. The
        # box is of whole pixels, as the positions of the model are
        # counted from its first pixel: a division that leaves half a
        # pixel puts every source half a pixel from where it is
        xmin = min(xmin, max(0, x - width // 2))
        ymin = min(ymin, max(0, y - width // 2))
        xmax = max(xmax, min(shape[0], x + width // 2 + 1))
        ymax = max(ymax, min(shape[1], y + width // 2 + 1))

        s_lims = [0.8 * min(sx, pixbeam.b * FWHM2CC), max(sy, sx) * 1.25]

        # Set up the parameters for the fit, including constraints
        prefix = f"c{len(included)}_"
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
            prefix + "sx", value=sx, min=s_lims[0], max=s_lims[1], vary=stage >= 3
        )
        params.add(
            prefix + "sy", value=sy, min=s_lims[0], max=s_lims[1], vary=stage >= 3
        )
        params.add(prefix + "theta", value=theta, vary=stage >= 3)
        params.add(prefix + "flags", value=0, vary=False)
        # this source is being refit so add it to the list
        included.append(src)

    if pixbeam is None or not included:
        return None
    params.add("components", value=len(included), vary=False)
    logger.debug(f" {len(included)} components being fit")
    # now we correct the xo/yo positions to be
    # relative to the sub-image
    logger.debug(f"xmxxymyx {xmin} {xmax} {ymin} {ymax}")
    for i in range(len(included)):
        prefix = f"c{i}_"
        # must update limits before the value as limits are
        # enforced when the value is updated
        params[prefix + "xo"].min -= xmin
        params[prefix + "xo"].max -= xmin
        params[prefix + "xo"].value -= xmin
        params[prefix + "yo"].min -= ymin
        params[prefix + "yo"].max -= ymin
        params[prefix + "yo"].value -= ymin

    return PriorIsland(
        params=params,
        sources=included,
        xmin=int(xmin),
        xmax=int(xmax),
        ymin=int(ymin),
        ymax=int(ymax),
        pixbeam=pixbeam,
    )


def cut_to_fwhm(data: NDArray[Any], island: PriorIsland) -> NDArray[Any]:
    """
    The pixels of the box of an island, blank where they are not within the
    FWHM of one of its sources.
    """
    # this .copy() will stop us from modifying the parent region when
    # we later apply our mask.
    idata: NDArray[Any] = data[island.box].copy()

    allx, ally = (grid.ravel() for grid in np.indices(idata.shape))
    # mask to include pixels that are withn the FWHM
    # of the sources being fit
    mask_params = copy.deepcopy(island.params)
    for i in range(int(mask_params["components"].value)):
        mask_params[f"c{i}_amp"].value = 1
    outside = np.where(ntwodgaussian_lmfit(mask_params)(allx, ally) <= 0.1)
    idata[allx[outside], ally[outside]] = np.nan
    return idata


def freeze_unseen(idata: NDArray[Any], params: lmfit.Parameters) -> None:
    """
    Check to see that each component has some data within the central 3x3
    pixels of it's location. If not then we don't fit that component: its
    parameters are fixed in `params` and it is flagged.
    """
    for i in range(int(params["components"].value)):
        prefix = f"c{i}_"
        # central pixel coords
        cx, cy = params[prefix + "xo"].value, params[prefix + "yo"].value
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


def refit_island(
    image: ImageData,
    isle: Sequence[ComponentSource],
    stage: int,
    *,
    inum: int,
    docov: bool,
    to_components: ResultToComponents,
) -> list[Source]:
    """
    Fit the sources of one island of a catalogue again in the image.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image.

    isle : [:class:`AegeanTools.models.ComponentSource`, ...]
        The sources of the island.

    stage : int
        Refitting stage.

    inum : int
        The number of the island.

    docov : bool
        Fit with the covariance of the noise.

    to_components : function
        The conversion to sources, which is a method of a SourceFinder.

    Returns
    -------
    sources : list
        The sources as they were fitted, or none if they could not be.
    """
    logger.debug("-=-")
    logger.debug(f"input island = {isle[0].island}, {len(isle)} components")

    island = prior_island(image, isle, stage)
    if island is None:
        logger.debug(f"No sources found in island {isle[-1].island}")
        return []
    params = island.params

    idata = cut_to_fwhm(image.img, island)

    non_nan_pix = int(np.count_nonzero(np.isfinite(idata)))
    logger.debug("island extracted:")
    logger.debug(f" x[{island.xmin}:{island.xmax}] y[{island.ymin}:{island.ymax}]")
    logger.debug(f" max = {np.nanmax(idata)}")
    logger.debug(
        f" total {idata.size}, masked {idata.size - non_nan_pix}, not masked {non_nan_pix}"
    )

    freeze_unseen(idata, params)

    # determine the number of free parameters and
    # if we have enough data for a fit
    nfree = np.count_nonzero([params[p].vary for p in params.keys()])
    logger.debug(params)
    result: FitResult
    if nfree < 1:
        logger.debug(" Island has no components to fit")
        result = DummyLM()
        model = params
    elif non_nan_pix < nfree:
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
        return []
    else:
        errs = np.nanmax(image.rmsimg[island.box])
        fit = _island_fit.fit_pixels(
            idata, params, pixbeam=island.pixbeam, noise=errs, docov=docov
        )
        result, model = fit.result, fit.model

    # convert the results to a source object
    # TODO allow for island fluxes in the refitting.
    island_data = IslandFittingData(
        inum,
        i=idata,
        offsets=(island.xmin, island.xmax, island.ymin, island.ymax),
        doislandflux=False,
        scalars=(4, 4, None),
    )
    # no island is measured, so these are all components
    new_src = cast(
        "list[ComponentSource]",
        to_components(result, model, island_data, isle[-1].flags),
    )

    for ns, s in zip(new_src, island.sources):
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
    return list(new_src)


def refit_islands(
    image: ImageData,
    group: Iterable[Sequence[ComponentSource]],
    stage: int,
    *,
    docov: bool,
    to_components: ResultToComponents,
    istart: int = 0,
) -> list[Source]:
    """
    Do island refitting (priorized fitting) on a group of islands.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image.

    group : list
        A list of components grouped by island.

    stage : int
        Refitting stage.

    docov : bool
        Fit with the covariance of the noise.

    to_components : function
        The conversion to sources, which is a method of a SourceFinder.

    istart : int
        The starting island number.

    Returns
    -------
    sources : list
        List of sources (and islands).
    """
    sources: list[Source] = []
    for inum, isle in enumerate(group, start=istart):
        sources.extend(
            refit_island(
                image,
                isle,
                stage,
                inum=inum,
                docov=docov,
                to_components=to_components,
            )
        )
    return sources


def prior_sources(
    catalogue: str | Sequence[ComponentSource],
) -> NDArray[Any]:
    """The sources of a catalogue, or of the file of one, as an array of them"""
    if isinstance(catalogue, str):
        return np.array(table_to_source_list(load_table(catalogue)))
    return np.array(catalogue)


def has_prior_parameters(source: ComponentSource) -> bool:
    """Whether a source has what a priorized fit starts from"""
    ok = True
    for param in ["ra", "dec", "peak_flux", "a", "b", "pa"]:
        if np.isnan(getattr(source, param)):
            logger.info(f"Source 0, is missing param '{param}'")
            ok = False
    return ok


def group_sources(
    sources: Sequence[ComponentSource],
    *,
    doregroup: bool,
    regroup_eps: float | None,
) -> list[list[ComponentSource]]:
    """
    The sources of a catalogue in the groups that are fitted together.

    Parameters
    ----------
    sources : [:class:`AegeanTools.models.ComponentSource`, ...]
        The sources.

    doregroup : bool
        Group the sources that are near each other. Otherwise the groups
        are the islands of the catalogue.

    regroup_eps : float or None
        Sources that are closer than this distance (in arcmin) are grouped.
        If None, then use 4x the average source major axis size.
    """
    if not doregroup:
        return list(island_itergen(sources))
    # compute eps if it's not defined
    if regroup_eps is None:
        # s.a is in arcsec but we assume regroup_eps is in arcmin
        regroup_eps = 4 * np.mean([s.a / 60 for s in sources])
    # convert regroup_eps into a value appropriate for a cartesian measure
    regroup_eps = np.sin(np.radians(regroup_eps / 60))
    # TODO: scale eps in some appropriate manner
    return cluster.regroup_dbscan(sources, eps=regroup_eps)


def fit_priorized(
    image: ImageData,
    catalogue: str | Sequence[ComponentSource],
    *,
    stage: int,
    ratio: float | None,
    doregroup: bool,
    regroup_eps: float | None,
    docov: bool,
    to_components: ResultToComponents,
    progress: bool = True,
) -> list[Source] | None:
    """
    Fit the sources of a catalogue again in an image.

    Parameters
    ----------
    image : :class:`AegeanTools._image_data.ImageData`
        The image.

    catalogue : str or list
        Input catalogue file name or list of ComponentSource objects.

    stage : int
        Refitting stage

    ratio : float
        If not None - ratio of image psf to catalog psf,
        otherwise interpret from catalogue or image if possible

    doregroup : bool
        Relabel all the islands/groups to ensure that nearby
        components are jointly fit.

    regroup_eps : float
        The linking parameter for regouping, see :func:`group_sources`.

    docov : bool
        If True then include covariance matrix in the fitting process.

    to_components : function
        The conversion to sources, which is a method of a SourceFinder.

    progress : bool
        Show a progress bar when fitting island groups

    Returns
    -------
    sources : list or None
        The sources that were measured, in order. None if the catalogue has
        no source that can be fitted.
    """
    input_sources = prior_sources(catalogue)

    if len(input_sources) < 1:
        logger.debug("No input sources for priorized fitting")
        return None

    # reject sources with missing params
    if not has_prior_parameters(input_sources[0]):
        logger.error("Missing parameters! Not fitting.")
        logger.error("Maybe your table is missing or mis-labeled columns?")
        return None

    # Do the resizing
    logger.info(f"{len(input_sources)} sources in catalog")
    accepted = cluster.resize(input_sources, ratio=ratio, wcshelper=image.wcshelper)
    logger.info(f"{len(accepted)} sources accepted")

    if len(accepted) < 1:
        logger.debug("No sources accepted for priorized fitting")
        return None

    groups = group_sources(accepted, doregroup=doregroup, regroup_eps=regroup_eps)

    logger.info("Begin fitting")

    # the islands are fitted in groups
    island_groups = [
        groups[start : start + PRIOR_GROUP_SIZE]
        for start in range(0, len(groups), PRIOR_GROUP_SIZE)
    ]

    sources: list[Source] = []
    with tqdm(
        total=len(island_groups),
        desc="Refitting Island Groups",
        disable=not progress,
    ) as pbar:
        for i, group in enumerate(island_groups):
            # the numbers of the islands go on from one group to the next
            sources.extend(
                refit_islands(
                    image,
                    group,
                    stage,
                    docov=docov,
                    to_components=to_components,
                    istart=i * PRIOR_GROUP_SIZE,
                )
            )
            # update bar as each individual island is fit
            pbar.update(1)

    return sorted(sources)
