#! /usr/bin/env python
"""
Describe sky areas as a collection of HEALPix pixels
"""

from __future__ import annotations

import _pickle as cPickle
import datetime
import os
from collections.abc import Iterable, Sequence
from typing import Any

import astropy.units as u
import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from numpy.typing import NDArray

__author__ = "Paul Hancock"

# One angle, or several of them
Angles = float | Iterable[float]


class Region:
    """
    A Region object represents a footprint on the sky. This is done in a way
    similar to a MOC. The region is stored as a list of healpix pixels,
    allowing for binary set-like operations.

    Attributes
    ----------
    maxdepth : int
        The depth or resolution of the region. At the deepest level there will
        be 4*2**maxdepth pixels on the sky. Default = 11

    pixeldict : dict
        A dictionary of sets, each set containing the pixels within the region.
        The sets are indexed by their layer number.

    demoted : set
        A representation of this region at the deepest layer.
    """

    def __init__(self, maxdepth: int = 11) -> None:
        self.maxdepth = maxdepth
        self.pixeldict: dict[int, set[int]] = dict(
            (i, set()) for i in range(1, maxdepth + 1)
        )
        self.demoted: set[int] = set()
        return

    @classmethod
    def load(cls, mimfile: str) -> Region:
        """
        Create a region object from the given file.

        Parameters
        ----------
        mimfile : str
            File to load.

        Returns
        -------
        region : `AegeanTools.regions.Region`
            A region object
        """
        with open(mimfile, "rb") as f:
            reg = cPickle.load(f)
        return reg

    def save(self, mimfile: str) -> None:
        """
        Save this region to a file

        Parameters
        ----------
        mimfile : str
            File to write
        """
        with open(mimfile, "wb") as f:
            cPickle.dump(self, f, protocol=2)
        return

    def __repr__(self) -> str:
        r = "Region with maximum depth {0}, and total area {1:5.2g} deg^2"
        return r.format(self.maxdepth, self.get_area())

    def add_circles(
        self, ra_cen: Angles, dec_cen: Angles, radius: Angles, depth: int | None = None
    ) -> None:
        """
        Add one or more circles to this region

        Parameters
        ----------
        ra_cen, dec_cen, radius : float or list
            The center and radius of the circle or circles to add to this
            region. Units = radians.

        depth : int
            The depth at which the given circles will be inserted.

        """
        if depth is None or depth > self.maxdepth:
            depth = self.maxdepth
        sky: list[Any]
        rad: Any
        try:
            # single angles are not iterable, which is a TypeError
            sky = list(zip(ra_cen, dec_cen))  # type: ignore[arg-type]
            rad = radius
        except TypeError:
            sky = [[ra_cen, dec_cen]]
            rad = [radius]
        vectors = self.sky2vec(np.array(sky))
        for vec, r in zip(vectors, np.array(rad)):
            pix = hp.query_disc(2**depth, vec, r, inclusive=True, nest=True)
            self.add_pixels(pix, depth)
        self._renorm()
        return

    def add_poly(
        self,
        positions: Sequence[Sequence[float]] | NDArray[np.floating[Any]],
        depth: int | None = None,
    ) -> None:
        """
        Add a single polygon to this region.

        Parameters
        ----------
        positions : [[ra, dec], ...]
            Positions for the vertices of the polygon. The polygon needs to be
            convex and non-intersecting.

        depth : int
            The deepth at which the polygon will be inserted.
        """
        if not (len(positions) >= 3):
            raise AssertionError("A minimum of three coordinate pairs are required")

        if depth is None or depth > self.maxdepth:
            depth = self.maxdepth

        ras, decs = np.array(list(zip(*positions)))
        sky = self.radec2sky(ras, decs)
        pix = hp.query_polygon(2**depth, self.sky2vec(sky), inclusive=True, nest=True)
        self.add_pixels(pix, depth)
        self._renorm()
        return

    def add_pixels(self, pix: Iterable[int], depth: int) -> None:
        """
        Add one or more HEALPix pixels to this region.

        Parameters
        ----------
        pix : int or iterable
            The pixels to be added

        depth : int
            The depth at which the pixels are added.
        """
        if depth not in self.pixeldict:
            self.pixeldict[depth] = set()
        self.pixeldict[depth].update(set(pix))

    def get_area(self, degrees: bool = True) -> float:
        """
        Calculate the total area represented by this region.

        Parameters
        ----------
        degrees : bool
            If True then return the area in square degrees, otherwise use
            steradians. Default = True.

        Returns
        -------
        area : float
            The area of the region.
        """
        area: float = 0
        for d in range(1, self.maxdepth + 1):
            area += len(self.pixeldict[d]) * hp.nside2pixarea(2**d, degrees=degrees)
        return area

    def get_demoted(self) -> set[int]:
        """
        Get a representation of this region at the deepest level.

        Returns
        -------
        demoted : set
            A set of pixels, at the highest resolution.
        """
        self._demote_all()
        return self.demoted

    def _demote_all(self) -> None:
        """
        Convert the multi-depth pixeldict into a single set of pixels at the
        deepest layer.

        The result is cached, and reset when any changes are made to this
        region.
        """
        # only do the calculations if the demoted list is empty
        if len(self.demoted) == 0:
            pd = self.pixeldict
            for d in range(1, self.maxdepth):
                for p in pd[d]:
                    pd[d + 1].update(set((4 * p, 4 * p + 1, 4 * p + 2, 4 * p + 3)))
                pd[d] = set()  # clear the pixels from this level
            self.demoted = pd[d + 1]
        return

    def _renorm(self) -> None:
        """
        Remake the pixel dictionary, merging groups of pixels at level N into a
        single pixel at level N-1
        """
        self.demoted = set()
        # convert all to lowest level
        self._demote_all()
        # now promote as needed
        for d in range(self.maxdepth, 2, -1):
            plist = self.pixeldict[d].copy()
            for p in plist:
                if p % 4 == 0:
                    nset = set((p, p + 1, p + 2, p + 3))
                    if p + 1 in plist and p + 2 in plist and p + 3 in plist:
                        # remove the four pixels from this level
                        self.pixeldict[d].difference_update(nset)
                        # add a new pixel to the next level up
                        # p is a multiple of 4, but this is stored as a float
                        self.pixeldict[d - 1].add(p / 4)  # type: ignore[arg-type]
        self.demoted = set()
        return

    def sky_within(
        self, ra: Angles, dec: Angles, degin: bool = False
    ) -> NDArray[np.bool_]:
        """
        Test whether a sky position is within this region

        Parameters
        ----------
        ra, dec : float
            Sky position.

        degin : bool
            If True the ra/dec is interpreted as degrees, otherwise as radians.
            Default = False.

        Returns
        -------
        within : bool
            True if the given position is within one of the region's pixels.
        """
        sky = self.radec2sky(ra, dec)

        if degin:
            sky = np.radians(sky)

        theta_phi = self.sky2ang(sky)
        # Set values that are nan to be zero and record a mask
        mask = np.bitwise_not(np.logical_and.reduce(np.isfinite(theta_phi), axis=1))
        theta_phi[mask, :] = 0

        theta, phi = theta_phi.transpose()
        pix = hp.ang2pix(2**self.maxdepth, theta, phi, nest=True)
        pixelset = self.get_demoted()
        result = np.isin(pix, list(pixelset))
        # apply the mask and set the shonky values to False
        result[mask] = False
        return result

    def union(self, other: Region, renorm: bool = True) -> None:
        """
        Add another Region by performing union on their pixlists.

        Parameters
        ----------
        other : :class:`AegeanTools.regions.Region`
            The region to be combined.

        renorm : bool
            Perform renormalisation after the operation?
            Default = True.
        """
        # merge the pixels that are common to both
        for d in range(1, min(self.maxdepth, other.maxdepth) + 1):
            self.add_pixels(other.pixeldict[d], d)

        # if the other region is at higher resolution, then include a degraded
        # version of the remaining pixels.
        if self.maxdepth < other.maxdepth:
            for d in range(self.maxdepth + 1, other.maxdepth + 1):
                for p in other.pixeldict[d]:
                    # promote this pixel to self.maxdepth
                    pp = p / 4 ** (d - self.maxdepth)
                    self.pixeldict[self.maxdepth].add(pp)
        if renorm:
            self._renorm()
        return

    def without(self, other: Region) -> None:
        """
        Subtract another Region by performing a difference operation on their
        pixlists.

        Requires both regions to have the same maxdepth.

        Parameters
        ----------
        other : :class:`AegeanTools.regions.Region`
            The region to be combined.
        """
        # work only on the lowest level
        # TODO: Allow this to be done for regions with different depths.
        if not (self.maxdepth == other.maxdepth):
            raise AssertionError("Regions must have the same maxdepth")
        self._demote_all()
        opd = set(other.get_demoted())
        self.pixeldict[self.maxdepth].difference_update(opd)
        self._renorm()
        return

    def intersect(self, other: Region) -> None:
        """
        Combine with another Region by performing intersection on their
        pixlists.

        Requires both regions to have the same maxdepth.

        Parameters
        ----------
        other : :class:`AegeanTools.regions.Region`
            The region to be combined.
        """
        # work only on the lowest level
        # TODO: Allow this to be done for regions with different depths.
        if not (self.maxdepth == other.maxdepth):
            raise AssertionError("Regions must have the same maxdepth")
        self._demote_all()
        opd = set(other.get_demoted())
        self.pixeldict[self.maxdepth].intersection_update(opd)
        self._renorm()
        return

    def symmetric_difference(self, other: Region) -> None:
        """
        Combine with another Region by performing the symmetric difference of
        their pixlists.

        Requires both regions to have the same maxdepth.

        Parameters
        ----------
        other : :class:`AegeanTools.regions.Region`
            The region to be combined.
        """
        # work only on the lowest level
        # TODO: Allow this to be done for regions with different depths.
        if not (self.maxdepth == other.maxdepth):
            raise AssertionError("Regions must have the same maxdepth")
        self._demote_all()
        opd = set(other.get_demoted())
        self.pixeldict[self.maxdepth].symmetric_difference_update(opd)
        self._renorm()
        return

    def write_reg(self, filename: str) -> None:
        """
        Write a ds9 region file that represents this region as a set of
        diamonds.

        Parameters
        ----------
        filename : str
            File to write
        """
        with open(filename, "w") as out:
            for d in range(1, self.maxdepth + 1):
                for p in self.pixeldict[d]:
                    line = "fk5; polygon("
                    # the following int() gets around some problems with
                    # np.int64 that exist prior to numpy v 1.8.1
                    vectors = list(zip(*hp.boundaries(2**d, int(p), step=1, nest=True)))
                    positions = []
                    for sky in self.vec2sky(np.array(vectors), degrees=True):
                        ra, dec = sky
                        pos = SkyCoord(ra / 15, dec, unit=(u.degree, u.degree))
                        positions.append(pos.ra.to_string(sep=":", precision=2))
                        positions.append(pos.dec.to_string(sep=":", precision=2))
                    line += ",".join(positions)
                    line += ")"
                    print(line, file=out)
        return

    def write_fits(self, filename: str, moctool: str = "") -> None:
        """
        Write a fits file representing the MOC of this region.

        Parameters
        ----------
        filename : str
            File to write

        moctool : str
            String to be written to fits header with key "MOCTOOL".
            Default = ''
        """
        datafile = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "data", "MOC.fits"
        )
        hdulist = fits.open(datafile)
        cols = fits.Column(name="NPIX", array=self._uniq(), format="1K")
        tbhdu = fits.BinTableHDU.from_columns([cols])
        hdulist[1] = tbhdu
        hdulist[1].header["PIXTYPE"] = ("HEALPIX ", "HEALPix magic code")
        hdulist[1].header["ORDERING"] = ("NUNIQ ", "NUNIQ coding method")
        hdulist[1].header["COORDSYS"] = ("C ", "ICRS reference frame")
        hdulist[1].header["MOCORDER"] = (self.maxdepth, "MOC resolution (best order)")
        hdulist[1].header["MOCTOOL"] = (moctool, "Name of the MOC generator")
        hdulist[1].header["MOCTYPE"] = ("CATALOG", "Source type (IMAGE or CATALOG)")
        hdulist[1].header["MOCID"] = (" ", "Identifier of the collection")
        hdulist[1].header["ORIGIN"] = (" ", "MOC origin")
        time = datetime.datetime.now(datetime.timezone.utc)
        hdulist[1].header["DATE"] = (
            datetime.datetime.strftime(time, format="%Y-%m-%dT%H:%M:%SZ"),
            "MOC creation date",
        )
        hdulist.writeto(filename, overwrite=True)
        return

    def _uniq(self) -> list[int]:
        """
        Create a list of all the pixels that cover this region.
        This list contains overlapping pixels of different orders.

        Returns
        -------
        pix : list
            A list of HEALPix pixel numbers.
        """
        pd: list[int] = []
        for d in range(1, self.maxdepth):
            pd.extend(map(lambda x: int(4 ** (d + 1) + x), self.pixeldict[d]))
        return sorted(pd)

    @staticmethod
    def radec2sky(ra: Angles, dec: Angles) -> NDArray[Any]:
        """
        Convert [ra], [dec] to [(ra[0], dec[0]),....]
        and also  ra,dec to [(ra,dec)] if ra/dec are not iterable

        Parameters
        ----------
        ra, dec : float or iterable
            Sky coordinates

        Returns
        -------
        sky : numpy.array
            array of (ra,dec) coordinates.
        """
        try:
            # single angles are not iterable, which is a TypeError
            sky = np.array(list(zip(ra, dec)))  # type: ignore[arg-type]
        except TypeError:
            sky = np.array([(ra, dec)])
        return sky

    @staticmethod
    def sky2ang(sky: NDArray[Any]) -> NDArray[Any]:
        """
        Convert ra,dec coordinates to theta,phi coordinates
        ra -> phi
        dec -> theta

        Parameters
        ----------
        sky : numpy.array
            Array of (ra,dec) coordinates.
            See :func:`AegeanTools.regions.Region.radec2sky`

        Returns
        -------
        theta_phi : numpy.array
            Array of (theta,phi) coordinates.
        """
        try:
            theta_phi = sky.copy()
        except AttributeError:
            theta_phi = np.array(sky)
        theta_phi[:, [1, 0]] = theta_phi[:, [0, 1]]
        theta_phi[:, 0] = np.pi / 2 - theta_phi[:, 0]
        # # force 0<=theta<=2pi
        # theta_phi[:, 0] -= 2*np.pi*(theta_phi[:, 0]//(2*np.pi))
        # # and now -pi<=theta<=pi
        # theta_phi[:, 0] -= (theta_phi[:, 0] > np.pi)*2*np.pi
        return theta_phi

    @classmethod
    def sky2vec(cls, sky: NDArray[Any]) -> NDArray[Any]:
        """
        Convert sky positions in to 3d-vectors on the unit sphere.

        Parameters
        ----------
        sky : numpy.array
            Sky coordinates as an array of (ra,dec) in radians

        Returns
        -------
        vec : numpy.array
            Unit vectors as an array of (x,y,z)

        See Also
        --------
        :func:`AegeanTools.regions.Region.vec2sky`
        """
        theta_phi = cls.sky2ang(sky)
        theta, phi = map(np.array, list(zip(*theta_phi)))
        vec = hp.ang2vec(theta, phi)
        return vec

    @classmethod
    def vec2sky(cls, vec: NDArray[Any], degrees: bool = False) -> NDArray[Any]:
        """
        Convert [x,y,z] vectors into sky coordinates ra,dec

        Parameters
        ----------
        vec : numpy.array
            Unit vectors as an array of (x,y,z)

        degrees : bool
            If true then return values in degrees.
            Default [False] returns values in radians.

        Returns
        -------
        sky : numpy.array
            Sky coordinates as an array of (ra,dec)

        See Also
        --------
        :func:`AegeanTools.regions.Region.sky2vec`
        """
        theta, phi = hp.vec2ang(vec)
        ra = phi
        dec = np.pi / 2 - theta

        if degrees:
            ra = np.degrees(ra)
            dec = np.degrees(dec)
        return cls.radec2sky(ra, dec)
